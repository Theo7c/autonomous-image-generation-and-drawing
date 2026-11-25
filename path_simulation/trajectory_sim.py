"""
trajectory_sim.py

Hardware-faithful mm-scale 2D trajectory tracking simulator for the
position-commanded Dual-Shoulder 5-Bar Drawing Robot:

  - **STS3215 Position-Commanded Plant (100 Hz)**:
      Instead of an unbounded acceleration double-integrator, each step sends
      target joint positions `(q_r1_cmd, q_l1_cmd)` (quantized to 12-bit
      STS3215 ticks 0..4095) derived from `p_cmd`:
        - Open-loop sends `p_cmd = p_ref` directly.
        - Closed-loop sends `p_cmd = p_ref + u_corr` from outer-loop PI/PID.
      The physical pen nib position is computed directly from where `p_cmd`
      drives the linkage, incorporating real mechanical error sources:
        1. Uncalibrated servo horn / spline zeroing offset (`encoder_bias_deg`)
        2. Gear backlash & servo deadband jitter (`encoder_backlash_deg`)
        3. Link-length machining tolerance (`link_tolerance_mm`)
        4. Velocity-opposing paper-nib compliance flex (`nib_flex_mm`)
        5. First-order STS3215 mechanical settling response (`servo_alpha`)
  - **Dual-Rate Sensing & 6-State Bias-Observing Kalman Filter**:
      - 100 Hz STS3215 12-bit magnetic encoder 5-bar FK (smooth & high-rate,
        but blind to spline offset, link tolerance, and distal nib flex).
      - 40 Hz HC-SR04 ultrasonic ToF trilateration on the pen carriage itself
        (DS18B20 temperature-compensated, unbiased absolute nib reference, with
        chi-squared Mahalanobis gating to reject multipath outliers).
      - 6-state KF `[x, y, vx, vy, bx, by]` estimates the combined mechanical
        and compliance bias `(bx, by)` online so outer-loop control drives the
        physical pen nib onto the reference curve to ~1 mm RMSE.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

try:
    from .ik_solver import (
        L1_MM,
        L2_MM,
        SHOULDER_HALF_SPAN_MM,
        angle_to_sts3215_ticks,
        forward_kinematics_5bar_from_shoulders,
        map_path_to_workspace,
        solve_dual_shoulder_ik,
        sts3215_ticks_to_angle,
    )
    from .ultrasonic import (
        DEFAULT_FIXED_LATENCY_US,
        DEFAULT_TEMP_C,
        RX_HALF_SPAN_MM,
        simulate_tof_measurements,
        trilaterate_pen_position,
    )
except ImportError:
    from ik_solver import (
        L1_MM,
        L2_MM,
        SHOULDER_HALF_SPAN_MM,
        angle_to_sts3215_ticks,
        forward_kinematics_5bar_from_shoulders,
        map_path_to_workspace,
        solve_dual_shoulder_ik,
        sts3215_ticks_to_angle,
    )
    from ultrasonic import (
        DEFAULT_FIXED_LATENCY_US,
        DEFAULT_TEMP_C,
        RX_HALF_SPAN_MM,
        simulate_tof_measurements,
        trilaterate_pen_position,
    )


def load_workspace_path(
    filename: str | Path = "data/sample_paths/frieren_path.npy",
    num_waypoints: int | None = 800,
) -> np.ndarray:
    """Loads a raw `.npy` path and maps it onto the physical A4 workspace in mm."""
    raw = np.load(filename)
    return map_path_to_workspace(raw, num_waypoints=num_waypoints)


def _evaluate_sts3215_plant(
    p_cmd_mm: np.ndarray,
    p_prev_mm: np.ndarray,
    vel_dir_unit: np.ndarray,
    servo_alpha: float,
    encoder_bias_deg: tuple[float, float],
    encoder_backlash_deg: float,
    link_tolerance_mm: float,
    nib_flex_mm: float,
    vib_std_mm: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the actual physical pen-tip position `p_true` and the 100 Hz
    STS3215 encoder-reported FK position `z_enc` directly from the commanded
    Cartesian position `p_cmd_mm`.

    Returns:
        Tuple `(p_true_mm, z_enc_mm)` of shape `(2,)` each.
    """
    # 1. Commanded joint angles -> 12-bit STS3215 UART tick command
    joints_cmd, _ = solve_dual_shoulder_ik(
        p_cmd_mm, L1=L1_MM, L2=L2_MM, d=SHOULDER_HALF_SPAN_MM, strict=False
    )
    q_r_cmd = sts3215_ticks_to_angle(angle_to_sts3215_ticks(float(joints_cmd[0])))
    q_l_cmd = sts3215_ticks_to_angle(angle_to_sts3215_ticks(float(joints_cmd[2])))

    # 2. Physical shaft angles include spline zeroing offset + gear backlash jitter
    bias_rad = np.radians(encoder_bias_deg)
    backlash_rad = np.radians(rng.normal(0.0, encoder_backlash_deg, size=2))

    q_r_phys = q_r_cmd - bias_rad[0] + backlash_rad[0]
    q_l_phys = q_l_cmd - bias_rad[1] + backlash_rad[1]

    # 3. Physical pen nib position through slightly imperfect real link lengths + nib flex
    p_fk_phys = forward_kinematics_5bar_from_shoulders(
        q_r_phys,
        q_l_phys,
        L1=L1_MM + link_tolerance_mm,
        L2=L2_MM - 0.5 * link_tolerance_mm,
        d=SHOULDER_HALF_SPAN_MM,
    )
    vib = rng.normal(0.0, vib_std_mm, size=2) if vib_std_mm > 0.0 else np.zeros(2)
    p_static_true = p_fk_phys - nib_flex_mm * vel_dir_unit + vib

    # 4. First-order STS3215 servo settling blend toward commanded position
    p_true = (1.0 - servo_alpha) * p_prev_mm + servo_alpha * p_static_true

    # 5. What the 100 Hz STS3215 magnetic encoders report:
    # Encoders see the motor shafts relative to their (biased) zero tick, so
    # nominal FK is blind to spline bias, link tolerance, and distal nib flex.
    q_r_enc = sts3215_ticks_to_angle(angle_to_sts3215_ticks(q_r_cmd + 0.35 * backlash_rad[0]))
    q_l_enc = sts3215_ticks_to_angle(angle_to_sts3215_ticks(q_l_cmd + 0.35 * backlash_rad[1]))
    p_enc_static = forward_kinematics_5bar_from_shoulders(
        q_r_enc, q_l_enc, L1=L1_MM, L2=L2_MM, d=SHOULDER_HALF_SPAN_MM
    )
    # Apply matching servo lag to encoder shaft readout
    z_enc = (1.0 - servo_alpha) * (p_prev_mm + (p_enc_static - p_static_true)) + servo_alpha * p_enc_static
    return p_true, z_enc


def run_sensor_fusion_simulation(
    coords_mm: np.ndarray,
    gains: tuple[float, float, float] = (0.35, 6.0, 0.0),
    control_hz: float = 100.0,
    ultrasonic_hz: float = 40.0,
    servo_alpha: float = 0.72,
    encoder_backlash_deg: float = 0.16,
    encoder_bias_deg: tuple[float, float] = (0.45, -0.40),
    link_tolerance_mm: float = 0.6,
    nib_flex_mm: float = 1.0,
    vib_std_mm: float = 0.15,
    ultrasonic_jitter_us: float = 3.0,
    ultrasonic_outlier_prob: float = 0.025,
    temp_c: float = DEFAULT_TEMP_C,
    sensor_mode: str = "fused",
    mahalanobis_gate_sq: float = 11.34,  # 99.6% chi-square threshold for 2 DOF
    seed: int = 42,
) -> dict:
    """
    Simulates 100 Hz position-commanded STS3215 trajectory execution with
    100 Hz encoder FK + 40 Hz HC-SR04 ultrasonic ToF trilateration fusion.

    Args:
        coords_mm: Reference drawing trajectory `(N, 2)` in mm inside A4 workspace.
        gains: Outer-loop position trim gains `(Kp, Ki, Kd)` where `Kp` is
            dimensionless proportional trim, `Ki` is integral trim rate (1/s),
            and `Kd` is optional velocity-lead damping (default `0.0`).
        control_hz: Servo command & encoder readout rate (default 100 Hz).
        ultrasonic_hz: HC-SR04 ToF trilateration rate (default 40 Hz).
        servo_alpha: First-order servo step settling factor in `(0, 1]`
            (`1.0` = instantaneous target step, `0.72` ≈ 14 ms settling time).
        encoder_backlash_deg: Random servo gear backlash std dev in degrees.
        encoder_bias_deg: Uncalibrated spline zeroing error `(right_deg, left_deg)`.
        link_tolerance_mm: Physical upper-arm/forearm machining tolerance in mm.
        nib_flex_mm: Paper-nib compliance deflection opposing motion in mm.
        vib_std_mm: High-frequency pen vibration std dev in mm.
        ultrasonic_jitter_us: HC-SR04 timing jitter std dev in microseconds.
        ultrasonic_outlier_prob: Probability of a multipath reflection spike.
        temp_c: Ambient temperature measured by DS18B20 in Celsius.
        sensor_mode: `'fused'`, `'encoder_only'`, or `'ultrasonic_only'`.
        mahalanobis_gate_sq: Chi-squared gate rejecting ultrasonic multipath spikes.
        seed: Random seed for reproducible benchmarking.

    Returns:
        Dictionary containing aligned trajectories (`ref_xy`, `true_xy`, `est_xy`,
        `open_loop_xy`, `enc_meas_xy`, `us_meas_xy`, `us_accepted_mask`),
        RMSE metrics in mm, and ultrasonic outlier gating statistics.
    """
    rng = np.random.default_rng(seed)
    pts = np.asarray(coords_mm, dtype=float)
    n_steps = len(pts)
    if n_steps < 4:
        raise ValueError("Reference path must contain at least 4 waypoints.")

    dt = 1.0 / float(control_hz)
    us_period = 1.0 / float(ultrasonic_hz)
    kp, ki, kd = gains

    v_ref = np.gradient(pts, dt, axis=0)
    v_norms = np.linalg.norm(v_ref, axis=1, keepdims=True)
    vel_dirs = np.where(v_norms > 1e-6, v_ref / np.maximum(v_norms, 1e-6), 0.0)

    # 6-state Bias-Observing Multi-Rate Kalman Filter: [x, y, vx, vy, bx, by]^T
    # Predicts position directly from the servo position command + estimated bias,
    # while fusing 100 Hz encoder FK (biased, low jitter) and 40 Hz ultrasonic ToF (unbiased).
    F = np.array([
        [1.0 - servo_alpha, 0.0,               0.0, 0.0, -servo_alpha, 0.0         ],
        [0.0,               1.0 - servo_alpha, 0.0, 0.0, 0.0,          -servo_alpha],
        [0.0,               0.0,               0.5, 0.0, 0.0,          0.0         ],
        [0.0,               0.0,               0.0, 0.5, 0.0,          0.0         ],
        [0.0,               0.0,               0.0, 0.0, 1.0,          0.0         ],
        [0.0,               0.0,               0.0, 0.0, 0.0,          1.0         ],
    ])
    B_cmd = np.array([
        [servo_alpha, 0.0        ],
        [0.0,         servo_alpha],
        [0.0,         0.0        ],
        [0.0,         0.0        ],
        [0.0,         0.0        ],
        [0.0,         0.0        ],
    ])

    H_pos = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    ])
    H_enc = np.array([
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ])
    H_us = H_pos

    # Tight position process noise (we know p_cmd accurately), smooth bias random walk
    Q = np.diag([0.08, 0.08, 25.0, 25.0, 0.06, 0.06])
    R_enc = np.eye(2) * (0.35 ** 2)   # 100 Hz STS3215 encoders have crisp short-term repeatability
    R_us = np.eye(2) * (1.5 ** 2)     # 40 Hz HC-SR04 ToF trilateration: unbiased absolute anchor

    P = np.diag([2.0, 2.0, 25.0, 25.0, 25.0, 25.0])
    if sensor_mode == "encoder_only":
        P[4, 4] = 0.0
        P[5, 5] = 0.0
        Q[4, 4] = 0.0
        Q[5, 5] = 0.0

    # Shared initial position at pts[0]
    p_true = pts[0].copy()
    p_open = pts[0].copy()
    x_est = np.array([[pts[0, 0]], [pts[0, 1]], [v_ref[0, 0]], [v_ref[0, 1]], [0.0], [0.0]], dtype=float)
    u_trim = np.zeros(2, dtype=float)

    true_hist: list[np.ndarray] = [p_true.copy()]
    est_hist: list[np.ndarray] = [x_est[:2, 0].copy()]
    open_hist: list[np.ndarray] = [p_open.copy()]
    enc_hist: list[np.ndarray] = []
    us_hist: list[np.ndarray] = []
    us_accepted: list[bool] = []
    us_rejected_count = 0
    us_total_count = 0
    consecutive_rejects = 0

    next_us_time = 0.0

    for k in range(1, n_steps):
        t_now = k * dt
        p_ref_k = pts[k]
        p_ref_prev = pts[k - 1]
        vel_dir = vel_dirs[k]

        # Outer-loop position trim + direct bias feedforward from KF state (bx, by)
        pos_err = p_ref_prev - x_est[:2, 0]
        vel_err = v_ref[k - 1] - x_est[2:4, 0]
        u_trim = np.clip(u_trim + ki * pos_err * dt, -15.0, 15.0)
        lag_lead = ((1.0 - servo_alpha) / max(servo_alpha, 0.1)) * (p_ref_k - p_ref_prev)
        bias_ff = x_est[4:6, 0] if sensor_mode == "fused" else np.zeros(2)
        u_corr = np.clip(bias_ff + u_trim + kp * pos_err + kd * vel_err + lag_lead, -20.0, 20.0)

        p_cmd_closed = p_ref_k + u_corr
        p_cmd_open = p_ref_k  # Open-loop commands target path directly

        # Evaluate physical STS3215 plant directly from commanded positions
        p_true_prev = p_true.copy()
        p_true, z_enc_vec = _evaluate_sts3215_plant(
            p_cmd_mm=p_cmd_closed,
            p_prev_mm=p_true,
            vel_dir_unit=vel_dir,
            servo_alpha=servo_alpha,
            encoder_bias_deg=encoder_bias_deg,
            encoder_backlash_deg=encoder_backlash_deg,
            link_tolerance_mm=link_tolerance_mm,
            nib_flex_mm=nib_flex_mm,
            vib_std_mm=vib_std_mm,
            rng=rng,
        )
        p_open, _ = _evaluate_sts3215_plant(
            p_cmd_mm=p_cmd_open,
            p_prev_mm=p_open,
            vel_dir_unit=vel_dir,
            servo_alpha=servo_alpha,
            encoder_bias_deg=encoder_bias_deg,
            encoder_backlash_deg=encoder_backlash_deg,
            link_tolerance_mm=link_tolerance_mm,
            nib_flex_mm=nib_flex_mm,
            vib_std_mm=vib_std_mm,
            rng=rng,
        )
        enc_hist.append(z_enc_vec)

        # Kalman Predict (100 Hz) driven by the known position command `p_cmd_closed`
        x_pred = F @ x_est + B_cmd @ p_cmd_closed.reshape(2, 1)
        x_pred[2:4, 0] = (x_pred[:2, 0] - x_est[:2, 0]) / dt
        P_pred = F @ P @ F.T + Q

        # Channel 1: 100 Hz STS3215 Encoder 5-Bar FK
        if sensor_mode in ("fused", "encoder_only"):
            z_enc = z_enc_vec.reshape(2, 1)
            S_enc = H_enc @ P_pred @ H_enc.T + R_enc
            K_enc = P_pred @ H_enc.T @ np.linalg.inv(S_enc)
            x_pred = x_pred + K_enc @ (z_enc - H_enc @ x_pred)
            I_KH = np.eye(6) - K_enc @ H_enc
            P_pred = I_KH @ P_pred @ I_KH.T + K_enc @ R_enc @ K_enc.T

        # Channel 2: 40 Hz HC-SR04 Ultrasonic ToF Trilateration (on physical pen carriage)
        if t_now + 1e-9 >= next_us_time:
            next_us_time += us_period
            t_l, t_r = simulate_tof_measurements(
                p_true,
                rx_half_span=RX_HALF_SPAN_MM,
                temp_c=temp_c,
                fixed_latency_us=DEFAULT_FIXED_LATENCY_US,
                jitter_us=ultrasonic_jitter_us,
                outlier_prob=ultrasonic_outlier_prob,
                rng=rng,
            )
            z_us_vec, valid = trilaterate_pen_position(
                t_l,
                t_r,
                rx_half_span=RX_HALF_SPAN_MM,
                temp_c=temp_c,
                fixed_latency_us=DEFAULT_FIXED_LATENCY_US,
            )
            us_hist.append(z_us_vec)
            us_total_count += 1

            accepted = False
            if valid and sensor_mode in ("fused", "ultrasonic_only"):
                z_us = z_us_vec.reshape(2, 1)
                innov = z_us - (H_us @ x_pred)
                S_us = H_us @ P_pred @ H_us.T + R_us
                S_inv = np.linalg.inv(S_us)
                maha_sq = float((innov.T @ S_inv @ innov).item())
                eff_gate = mahalanobis_gate_sq * (4.0 if consecutive_rejects >= 3 else 1.0)
                if maha_sq <= eff_gate:
                    K_us = P_pred @ H_us.T @ S_inv
                    x_pred = x_pred + K_us @ innov
                    I_KH = np.eye(6) - K_us @ H_us
                    P_pred = I_KH @ P_pred @ I_KH.T + K_us @ R_us @ K_us.T
                    accepted = True
                    consecutive_rejects = 0
                else:
                    us_rejected_count += 1
                    consecutive_rejects += 1
            elif not valid:
                us_rejected_count += 1
                consecutive_rejects += 1
            us_accepted.append(accepted)

        x_pred[2:4, 0] = (x_pred[:2, 0] - x_est[:2, 0]) / dt
        x_est = x_pred
        P = P_pred

        true_hist.append(p_true.copy())
        est_hist.append(x_est[:2, 0].copy())
        open_hist.append(p_open.copy())

    ref_trim = pts
    true_arr = np.asarray(true_hist)
    est_arr = np.asarray(est_hist)
    open_arr = np.asarray(open_hist)
    enc_arr = np.asarray(enc_hist)
    us_arr = np.asarray(us_hist) if us_hist else np.empty((0, 2))
    us_acc_arr = np.asarray(us_accepted, dtype=bool)

    rmse_open = float(np.sqrt(np.mean(np.sum((open_arr - ref_trim) ** 2, axis=1))))
    rmse_true_vs_ref = float(np.sqrt(np.mean(np.sum((true_arr - ref_trim) ** 2, axis=1))))
    rmse_est_vs_true = float(np.sqrt(np.mean(np.sum((est_arr - true_arr) ** 2, axis=1))))
    max_err_mm = float(np.max(np.linalg.norm(true_arr - ref_trim, axis=1)))

    return {
        "sensor_mode": sensor_mode,
        "ref_xy": ref_trim,
        "true_xy": true_arr,
        "est_xy": est_arr,
        "open_loop_xy": open_arr,
        "enc_meas_xy": enc_arr,
        "us_meas_xy": us_arr,
        "us_accepted_mask": us_acc_arr,
        "rmse_open_loop_mm": rmse_open,
        "rmse_tracking_mm": rmse_true_vs_ref,
        "rmse_estimation_mm": rmse_est_vs_true,
        "max_tracking_error_mm": max_err_mm,
        "us_total_pings": us_total_count,
        "us_rejected_outliers": us_rejected_count,
    }


def optimize_gains(
    coords_mm: np.ndarray,
    initial_guess: tuple[float, float, float] = (0.35, 6.0, 0.0),
    maxiter: int = 20,
) -> tuple[float, float, float]:
    """Uses Nelder-Mead optimization to tune outer-loop position trim gains."""
    def objective(params: np.ndarray) -> float:
        kp, ki, kd = params
        if kp < 0 or ki < 0 or kd < 0:
            return 1e6
        res = run_sensor_fusion_simulation(
            coords_mm,
            gains=(float(kp), float(ki), float(kd)),
            sensor_mode="fused",
            seed=42,
        )
        return res["rmse_tracking_mm"]

    result = minimize(objective, list(initial_guess), method="Nelder-Mead", options={"maxiter": maxiter})
    return (float(result.x[0]), float(result.x[1]), float(result.x[2]))


def plot_sensor_fusion_comparison(
    fused_res: dict,
    encoder_only_res: dict,
    ultrasonic_only_res: dict,
    save_path: str | Path,
) -> None:
    """Saves a two-panel engineering figure: A4 tracking overlay + RMSE bar benchmark."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 6.0), gridspec_kw={"width_ratios": [1.8, 1.0]}, facecolor="white"
    )

    ref = fused_res["ref_xy"]
    ax1.plot(ref[:, 0], ref[:, 1], "k--", linewidth=1.6, label="Reference Path", zorder=4)
    ax1.scatter(
        [ref[0, 0]], [ref[0, 1]],
        c="#16a34a", edgecolors="black", marker="*", s=140, zorder=7, label="Shared Start Point",
    )
    ax1.plot(
        fused_res["open_loop_xy"][:, 0],
        fused_res["open_loop_xy"][:, 1],
        color="#dd6b20",
        linewidth=1.2,
        alpha=0.70,
        label=f"Open-Loop IK ({fused_res['rmse_open_loop_mm']:.2f} mm)",
        zorder=2,
    )
    ax1.plot(
        encoder_only_res["true_xy"][:, 0],
        encoder_only_res["true_xy"][:, 1],
        color="#805ad5",
        linewidth=1.3,
        alpha=0.75,
        label=f"Encoder-Only FK ({encoder_only_res['rmse_tracking_mm']:.2f} mm)",
        zorder=3,
    )
    ax1.plot(
        fused_res["true_xy"][:, 0],
        fused_res["true_xy"][:, 1],
        color="#2b6cb0",
        linewidth=1.9,
        label=f"Fused Encoder+Ultrasonic ({fused_res['rmse_tracking_mm']:.2f} mm)",
        zorder=5,
    )

    us_pts = fused_res["us_meas_xy"]
    us_acc = fused_res["us_accepted_mask"]
    if len(us_pts) > 0:
        ax1.scatter(us_pts[us_acc, 0], us_pts[us_acc, 1], c="#38a169", s=7, alpha=0.35, label="Ultrasonic ToF (Accepted)", zorder=1)
        if np.any(~us_acc):
            ax1.scatter(us_pts[~us_acc, 0], us_pts[~us_acc, 1], c="#e53e3e", marker="x", s=26, label="Ultrasonic Outliers (Gated)", zorder=6)

    ax1.set_title("Dual-Shoulder 5-Bar Position-Commanded Tracking (mm)", fontweight="bold")
    ax1.set_xlabel("X Position (mm)")
    ax1.set_ylabel("Y Position (mm)")
    ax1.axis("equal")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 2: Tracking RMSE comparison
    labels = ["Open-Loop\nIK Servos", "Ultrasonic\nOnly (40 Hz)", "Encoder FK\nOnly (100 Hz)", "Fused KF+PID\n(100+40 Hz)"]
    values = [
        fused_res["rmse_open_loop_mm"],
        ultrasonic_only_res["rmse_tracking_mm"],
        encoder_only_res["rmse_tracking_mm"],
        fused_res["rmse_tracking_mm"],
    ]
    colors = ["#dd6b20", "#38a169", "#805ad5", "#2b6cb0"]
    bars = ax2.bar(labels, values, color=colors, width=0.58)
    for bar, val in zip(bars, values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.02,
            f"{val:.2f} mm",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_ylabel("Tracking RMSE vs. Reference (mm)")
    ax2.set_title("Sensor Fusion Benchmark", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.set_ylim(0, max(values) * 1.18)

    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved sensor-fusion tracking plot to '{out}'")


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run position-commanded STS3215 Dual-Shoulder 5-Bar multi-rate (100 Hz encoder + 40 Hz ultrasonic) simulation."
    )
    parser.add_argument(
        "input_npy",
        nargs="?",
        default="data/sample_paths/frieren_path.npy",
        help="Path to input (N, 2) `.npy` trajectory.",
    )
    parser.add_argument("--waypoints", type=int, default=800, help="Resampled waypoint count (at 100 Hz).")
    parser.add_argument("--optimize", action="store_true", help="Run Nelder-Mead outer-loop gain optimization.")
    parser.add_argument(
        "-o",
        "--output-plot",
        default="outputs/trajectory_tracking_results.png",
        help="Output path for the comparison figure.",
    )
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    coords_mm = load_workspace_path(args.input_npy, num_waypoints=args.waypoints)

    gains = optimize_gains(coords_mm) if args.optimize else (0.35, 6.0, 0.0)
    fused = run_sensor_fusion_simulation(coords_mm, gains=gains, sensor_mode="fused", seed=42)
    enc_only = run_sensor_fusion_simulation(coords_mm, gains=gains, sensor_mode="encoder_only", seed=42)
    us_only = run_sensor_fusion_simulation(coords_mm, gains=gains, sensor_mode="ultrasonic_only", seed=42)

    print("\n--- Position-Commanded 5-Bar Sensor Fusion Results (mm) ---")
    print(f"Outer Gains (Kp, Ki, Kd)     : {gains[0]:.3f}, {gains[1]:.2f}, {gains[2]:.4f}")
    print(f"Open-Loop IK Tracking RMSE   : {fused['rmse_open_loop_mm']:.2f} mm")
    print(f"Encoder-Only (100 Hz) RMSE   : {enc_only['rmse_tracking_mm']:.2f} mm")
    print(f"Ultrasonic-Only (40 Hz) RMSE : {us_only['rmse_tracking_mm']:.2f} mm")
    print(f"Fused KF + PID Tracking RMSE : {fused['rmse_tracking_mm']:.2f} mm")
    print(
        f"Ultrasonic Outliers Gated    : {fused['us_rejected_outliers']} / {fused['us_total_pings']} pings"
    )

    plot_sensor_fusion_comparison(fused, enc_only, us_only, args.output_plot)


if __name__ == "__main__":
    main()