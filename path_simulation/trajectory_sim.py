"""
trajectory_sim.py

Physically grounded mm-scale 2D trajectory tracking simulator for the
Dual-Shoulder 5-Bar Drawing Robot combining:
  - 100 Hz planar pen dynamics + feedforward + windowed PID acceleration control
  - 100 Hz STS3215 12-bit magnetic encoder feedback mapped through exact
    closed-chain 5-bar shoulder FK (smooth, high-rate, subject to gear backlash
    and slow mechanical/zeroing drift)
  - 40 Hz HC-SR04 ultrasonic ToF trilateration with DS18B20 temperature
    compensation (unbiased absolute pen-tip reference, subject to timing jitter
    and occasional multipath reflections)
  - Multi-rate Kalman Filter with chi-squared (Mahalanobis) innovation gating
    that rejects ultrasonic multipath outliers while fusing both channels.

Benchmarks Open-Loop vs. Encoder-Only vs. Ultrasonic-Only vs. Fused Kalman + PID.
"""

from __future__ import annotations

import argparse
from collections import deque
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
    num_waypoints: int | None = 1200,
) -> np.ndarray:
    """Loads a raw `.npy` path and maps it onto the physical A4 workspace in mm."""
    raw = np.load(filename)
    return map_path_to_workspace(raw, num_waypoints=num_waypoints)


def _measure_encoder_fk(
    xy_true_mm: np.ndarray,
    backlash_std_deg: float,
    shoulder_bias_deg: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simulates 100 Hz STS3215 magnetic encoder readout:
    true (x, y) -> dual-shoulder IK -> backlash + mounting bias -> 12-bit tick
    quantization -> closed-chain 5-bar shoulder FK -> (x_enc, y_enc).
    """
    joints, _ = solve_dual_shoulder_ik(xy_true_mm, L1=L1_MM, L2=L2_MM, d=SHOULDER_HALF_SPAN_MM, strict=False)
    q_r1_true, q_l1_true = float(joints[0]), float(joints[2])

    noise_rad = np.radians(rng.normal(0.0, backlash_std_deg, size=2))
    bias_rad = np.radians(shoulder_bias_deg)

    q_r1_meas = sts3215_ticks_to_angle(angle_to_sts3215_ticks(q_r1_true + noise_rad[0] + bias_rad[0]))
    q_l1_meas = sts3215_ticks_to_angle(angle_to_sts3215_ticks(q_l1_true + noise_rad[1] + bias_rad[1]))
    return forward_kinematics_5bar_from_shoulders(q_r1_meas, q_l1_meas, L1=L1_MM, L2=L2_MM, d=SHOULDER_HALF_SPAN_MM)


def run_sensor_fusion_simulation(
    coords_mm: np.ndarray,
    gains: tuple[float, float, float] = (160.0, 25.0, 26.0),
    control_hz: float = 100.0,
    ultrasonic_hz: float = 40.0,
    sigma_process_mm_s2: float = 22.0,
    nib_friction_mm_s2: float = 80.0,
    open_loop_servo_kp: float = 22.0,
    open_loop_servo_kd: float = 6.5,
    encoder_backlash_deg: float = 0.18,
    encoder_bias_deg: tuple[float, float] = (0.45, -0.40),
    ultrasonic_jitter_us: float = 3.0,
    ultrasonic_outlier_prob: float = 0.025,
    temp_c: float = DEFAULT_TEMP_C,
    sensor_mode: str = "fused",
    mahalanobis_gate_sq: float = 11.34,  # 99.6% chi-square threshold for 2 DOF
    seed: int = 42,
) -> dict:
    """
    Runs the 100 Hz planar drawing simulation in millimetres for a physically
    realistic STS3215 servo-driven Dual-Shoulder 5-Bar linkage:

      - **Open-Loop IK**: Commands reference joint angles directly to the
        internal servo position loops (spring-damper stiffness `open_loop_servo_kp`,
        `open_loop_servo_kd`) without external pen-tip feedback. Stays physically
        bounded within ~4.5-6.0 mm of the drawing, limited by uncalibrated spline
        zeroing bias (`encoder_bias_deg`), paper-nib kinetic friction drag
        (`nib_friction_mm_s2`), compliant corner lag, and backlash/vibration.
      - **Encoder-Only (100 Hz)**: Closes an outer feedforward + PID loop using
        100 Hz STS3215 12-bit magnetic encoder 5-bar FK, rejecting dynamic
        friction drag & lag (~3.0-3.5 mm RMSE), but still limited by unobservable
        mechanical/spline offset.
      - **Ultrasonic-Only (40 Hz)**: Measures the actual pen nib directly via
        HC-SR04 ToF trilateration (unbiased absolute reference, ~1.5-2.0 mm RMSE).
      - **Fused 6-State Bias-Observing KF + PID (100 Hz + 40 Hz)**: Estimates
        encoder FK bias `(bx, by)` online from 40 Hz ultrasonic pings (with
        Mahalanobis outlier gating) while maintaining smooth 100 Hz encoder
        control (~1.1-1.5 mm RMSE).
    """
    rng = np.random.default_rng(seed)
    pts = np.asarray(coords_mm, dtype=float)
    n_steps = len(pts)
    if n_steps < 4:
        raise ValueError("Reference path must contain at least 4 waypoints.")

    dt = 1.0 / float(control_hz)
    us_period = 1.0 / float(ultrasonic_hz)
    kp, ki, kd = gains

    # Plant state (4D): [x, y, vx, vy]^T
    F_plant = np.array([
        [1.0, 0.0, dt,  0.0],
        [0.0, 1.0, 0.0, dt ],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    B_plant = np.array([
        [0.5 * dt ** 2, 0.0          ],
        [0.0,           0.5 * dt ** 2],
        [dt,            0.0          ],
        [0.0,           dt           ],
    ])

    # 6-state Bias-Observing Multi-Rate Kalman Filter: [x, y, vx, vy, bx, by]^T
    F = np.eye(6)
    F[:4, :4] = F_plant
    B = np.zeros((6, 2))
    B[:4, :] = B_plant

    H_pos = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    ])
    H_enc = np.array([
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ])
    H_us = H_pos  # Ultrasonic trilateration is an unbiased absolute reference

    Q = np.zeros((6, 6))
    # Residual unmodeled friction (~30%) + mechanical process disturbance
    eff_sigma = sigma_process_mm_s2 + 0.30 * nib_friction_mm_s2
    Q[:4, :4] = (B_plant @ B_plant.T) * (eff_sigma ** 2) + np.diag([1e-3, 1e-3, 5e-2, 5e-2])
    # Slow random walk on (bx, by) tracks the Cartesian rotation of constant angular shoulder bias
    Q[4, 4] = 0.008
    Q[5, 5] = 0.008

    # Encoder FK has tight short-term repeatability (~0.9 mm) once bias is tracked;
    # Ultrasonic has ~1.8 mm XY jitter (geometric dilution) and zero long-term bias.
    R_enc = np.eye(2) * (0.9 ** 2)
    R_us = np.eye(2) * (1.8 ** 2)

    P = np.diag([4.0, 4.0, 25.0, 25.0, 16.0, 16.0])

    # In encoder_only mode, bias is unobservable so lock its covariance to 0
    if sensor_mode == "encoder_only":
        P[4, 4] = 0.0
        P[5, 5] = 0.0
        Q[4, 4] = 0.0
        Q[5, 5] = 0.0

    error_window: deque[np.ndarray] = deque(maxlen=50)

    # Smooth central-difference reference velocity & discrete ZOH acceleration
    v_ref = np.gradient(pts, dt, axis=0)
    a_ref = np.diff(v_ref, axis=0) / dt

    # Initialize plant & estimator at exact initial reference state (pts[0], v_ref[0])
    x_true = np.array([[pts[0, 0]], [pts[0, 1]], [v_ref[0, 0]], [v_ref[0, 1]]], dtype=float)
    x_open = x_true.copy()
    x_est = np.array([[pts[0, 0]], [pts[0, 1]], [v_ref[0, 0]], [v_ref[0, 1]], [0.0], [0.0]], dtype=float)

    true_hist: list[np.ndarray] = [x_true[:2, 0].copy()]
    est_hist: list[np.ndarray] = [x_est[:2, 0].copy()]
    open_hist: list[np.ndarray] = [x_open[:2, 0].copy()]
    enc_hist: list[np.ndarray] = []
    us_hist: list[np.ndarray] = []
    us_accepted: list[bool] = []
    us_rejected_count = 0
    us_total_count = 0
    consecutive_rejects = 0

    next_us_time = 0.0

    def _friction_accel(vel_vec: np.ndarray, mag: float = nib_friction_mm_s2) -> np.ndarray:
        """Smooth kinetic paper-nib friction opposing pen velocity."""
        speed = float(np.linalg.norm(vel_vec))
        if speed < 1e-6 or mag <= 0.0:
            return np.zeros((2, 1))
        return -(mag * np.tanh(speed / 15.0) / speed) * vel_vec

    for k in range(n_steps - 1):
        t_now = k * dt
        target_pos = pts[k].reshape(2, 1)
        pos_error = target_pos - (H_pos @ x_est)
        error_window.append(pos_error.copy())
        error_integral = np.sum(np.array(error_window), axis=0) * dt

        target_vel = v_ref[k].reshape(2, 1)
        vel_error = target_vel - x_est[2:4]
        target_accel = a_ref[k].reshape(2, 1)

        # Closed-loop controller includes nominal (75%) friction feedforward + PID
        nom_fric_est = _friction_accel(x_est[2:4], mag=0.75 * nib_friction_mm_s2)
        u = target_accel - nom_fric_est + kp * pos_error + kd * vel_error + ki * error_integral
        u = np.clip(u, -1.5e4, 1.5e4)  # Physical motor torque/accel ceiling

        # Realistic open-loop servo-driven plant:
        # Internal servo loop tracks target_pos using its OWN biased shaft angle
        # without paper-friction compensation or outer-loop ultrasonic feedback.
        open_enc_pos = _measure_encoder_fk(
            x_open[:2, 0],
            backlash_std_deg=encoder_backlash_deg,
            shoulder_bias_deg=encoder_bias_deg,
            rng=rng,
        ).reshape(2, 1)
        u_open = (
            target_accel
            + open_loop_servo_kp * (target_pos - open_enc_pos)
            + open_loop_servo_kd * (target_vel - x_open[2:4])
        )
        u_open = np.clip(u_open, -1.5e4, 1.5e4)

        # Plant propagation with true paper-nib friction drag + mechanical disturbance
        accel_disturb = rng.normal(0.0, sigma_process_mm_s2, size=(2, 1))
        proc_noise = B_plant @ accel_disturb
        x_true = F_plant @ x_true + B_plant @ (u + _friction_accel(x_true[2:4])) + proc_noise
        x_open = F_plant @ x_open + B_plant @ (u_open + _friction_accel(x_open[2:4])) + proc_noise

        # Kalman Predict (100 Hz) with nominal friction model
        x_pred = F @ x_est + B @ (u + nom_fric_est)
        P_pred = F @ P @ F.T + Q

        # Channel 1: 100 Hz STS3215 Encoder 5-Bar FK
        z_enc_vec = _measure_encoder_fk(
            x_true[:2, 0],
            backlash_std_deg=encoder_backlash_deg,
            shoulder_bias_deg=encoder_bias_deg,
            rng=rng,
        )
        enc_hist.append(z_enc_vec)

        if sensor_mode in ("fused", "encoder_only"):
            z_enc = z_enc_vec.reshape(2, 1)
            S_enc = H_enc @ P_pred @ H_enc.T + R_enc
            K_enc = P_pred @ H_enc.T @ np.linalg.inv(S_enc)
            x_pred = x_pred + K_enc @ (z_enc - H_enc @ x_pred)
            I_KH = np.eye(6) - K_enc @ H_enc
            P_pred = I_KH @ P_pred @ I_KH.T + K_enc @ R_enc @ K_enc.T  # Joseph form

        # Channel 2: 40 Hz HC-SR04 Ultrasonic ToF Trilateration
        if t_now + 1e-9 >= next_us_time:
            next_us_time += us_period
            t_l, t_r = simulate_tof_measurements(
                x_true[:2, 0],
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
                # Consecutive-rejection safeguard prevents permanent filter lock-out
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

        x_est = x_pred
        P = P_pred

        true_hist.append(x_true[:2, 0].copy())
        est_hist.append(x_est[:2, 0].copy())
        open_hist.append(x_open[:2, 0].copy())

    ref_trim = pts  # Exact 1-to-1 time alignment from k=0..N-1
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
    initial_guess: tuple[float, float, float] = (120.0, 10.0, 25.0),
    maxiter: int = 20,
) -> tuple[float, float, float]:
    """Uses Nelder-Mead optimization to tune PID gains minimizing tracking RMSE (mm)."""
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
        alpha=0.65,
        label=f"Open-Loop ({fused_res['rmse_open_loop_mm']:.2f} mm)",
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

    ax1.set_title("Dual-Shoulder 5-Bar A4 Trajectory Tracking (mm)", fontweight="bold")
    ax1.set_xlabel("X Position (mm)")
    ax1.set_ylabel("Y Position (mm)")
    ax1.axis("equal")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 2: Tracking RMSE comparison
    labels = ["Open-Loop", "Ultrasonic\nOnly (40 Hz)", "Encoder FK\nOnly (100 Hz)", "Fused KF+PID\n(100+40 Hz)"]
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
        description="Run Dual-Shoulder 5-Bar multi-rate (100 Hz encoder + 40 Hz ultrasonic) Kalman + PID simulation."
    )
    parser.add_argument(
        "input_npy",
        nargs="?",
        default="data/sample_paths/frieren_path.npy",
        help="Path to input (N, 2) `.npy` trajectory.",
    )
    parser.add_argument("--waypoints", type=int, default=1000, help="Resampled waypoint count (at 100 Hz).")
    parser.add_argument("--optimize", action="store_true", help="Run Nelder-Mead PID gain optimization.")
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

    gains = optimize_gains(coords_mm) if args.optimize else (160.0, 25.0, 26.0)
    fused = run_sensor_fusion_simulation(coords_mm, gains=gains, sensor_mode="fused", seed=42)
    enc_only = run_sensor_fusion_simulation(coords_mm, gains=gains, sensor_mode="encoder_only", seed=42)
    us_only = run_sensor_fusion_simulation(coords_mm, gains=gains, sensor_mode="ultrasonic_only", seed=42)

    print("\n--- Dual-Shoulder 5-Bar Sensor Fusion Results (mm) ---")
    print(f"PID Gains (Kp, Ki, Kd)       : {gains[0]:.1f}, {gains[1]:.1f}, {gains[2]:.1f}")
    print(f"Open-Loop Tracking RMSE      : {fused['rmse_open_loop_mm']:.2f} mm")
    print(f"Ultrasonic-Only (40 Hz) RMSE : {us_only['rmse_tracking_mm']:.2f} mm")
    print(f"Encoder-Only (100 Hz) RMSE   : {enc_only['rmse_tracking_mm']:.2f} mm")
    print(f"Fused KF + PID Tracking RMSE : {fused['rmse_tracking_mm']:.2f} mm")
    print(
        f"Ultrasonic Outliers Gated    : {fused['us_rejected_outliers']} / {fused['us_total_pings']} pings"
    )

    plot_sensor_fusion_comparison(fused, enc_only, us_only, args.output_plot)


if __name__ == "__main__":
    main()