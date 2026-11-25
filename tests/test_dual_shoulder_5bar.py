"""Tests for Dual-Shoulder 5-Bar kinematics, ultrasonic ToF trilateration, multi-rate KF+PID, and URDF."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from path_simulation.ik_solver import (
    L1_MM,
    L2_MM,
    SHOULDER_HALF_SPAN_MM,
    angle_to_sts3215_ticks,
    forward_kinematics_5bar_from_shoulders,
    forward_kinematics_chains,
    map_path_to_workspace,
    solve_dual_shoulder_ik,
    sts3215_ticks_to_angle,
)
from path_simulation.trajectory_sim import run_sensor_fusion_simulation
from path_simulation.ultrasonic import (
    DEFAULT_FIXED_LATENCY_US,
    RX_HALF_SPAN_MM,
    simulate_tof_measurements,
    speed_of_sound_mm_per_us,
    trilaterate_pen_position,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_dual_shoulder_ik_fk_closure_across_a4_grid() -> None:
    # Singularity-free printable A4 grid: x in [-128.5, 128.5], y in [135, 305] mm
    xs = np.linspace(-128.5, 128.5, 15)
    ys = np.linspace(135.0, 305.0, 12)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack((xx.ravel(), yy.ravel()))

    joints, diag = solve_dual_shoulder_ik(grid, L1=L1_MM, L2=L2_MM, d=SHOULDER_HALF_SPAN_MM)
    assert diag["right_fk_max_error_mm"] < 1e-9
    assert diag["left_fk_max_error_mm"] < 1e-9
    assert diag["loop_closure_max_error_mm"] < 1e-9
    assert diag["reach_margin_mm"] > 5.0
    assert 45.0 < diag["min_transmission_angle_deg"]
    assert diag["max_transmission_angle_deg"] < 176.0

    # Elbow-outward convention: right elbow >= 0, left elbow <= 0
    assert np.all(joints[:, 1] >= 0.0)
    assert np.all(joints[:, 3] <= 0.0)

    # Shoulder-only closed-chain 5-bar FK must exactly recover grid coordinates
    recovered = forward_kinematics_5bar_from_shoulders(
        joints[:, 0], joints[:, 2], L1=L1_MM, L2=L2_MM, d=SHOULDER_HALF_SPAN_MM
    )
    assert np.max(np.linalg.norm(recovered - grid, axis=1)) < 1e-9


def test_dual_shoulder_ik_rejects_unreachable_target() -> None:
    with pytest.raises(ValueError, match="exceeds 5-bar max reach"):
        solve_dual_shoulder_ik(np.array([[0.0, 400.0]]), strict=True)


def test_dual_shoulder_ik_on_frieren_sample_path() -> None:
    raw = np.load(REPO_ROOT / "data/sample_paths/frieren_path.npy")
    mapped = map_path_to_workspace(raw)
    joints, diag = solve_dual_shoulder_ik(mapped)
    assert joints.shape == (len(raw), 4)
    assert diag["loop_closure_max_error_mm"] < 1e-9


def test_sts3215_tick_roundtrip() -> None:
    angles = np.linspace(-np.pi + 0.05, np.pi - 0.05, 50)
    ticks = angle_to_sts3215_ticks(angles)
    recovered = sts3215_ticks_to_angle(ticks)
    # 12-bit quantization bound: <= half a tick = pi / 4096 rad
    assert np.max(np.abs(recovered - angles)) <= (np.pi / 4096.0) + 1e-6


def test_ultrasonic_tof_trilateration_exact_and_temp_comp() -> None:
    assert np.isclose(speed_of_sound_mm_per_us(20.0), (331.3 + 0.606 * 20.0) * 1e-3)

    pts = np.array([[-120.0, 140.0], [0.0, 220.0], [125.0, 290.0]])
    t_l, t_r = simulate_tof_measurements(
        pts,
        rx_half_span=RX_HALF_SPAN_MM,
        temp_c=23.5,
        fixed_latency_us=DEFAULT_FIXED_LATENCY_US,
        jitter_us=0.0,
        outlier_prob=0.0,
    )
    rec_xy, valid = trilaterate_pen_position(
        t_l,
        t_r,
        rx_half_span=RX_HALF_SPAN_MM,
        temp_c=23.5,
        fixed_latency_us=DEFAULT_FIXED_LATENCY_US,
    )
    assert np.all(valid)
    assert np.max(np.linalg.norm(rec_xy - pts, axis=1)) < 1e-9


def test_multi_rate_sensor_fusion_beats_open_loop_and_gates_outliers() -> None:
    t = np.linspace(0.0, 2.0 * np.pi, 400)
    circle = np.column_stack((80.0 * np.cos(t), 220.0 + 60.0 * np.sin(t)))

    zero_noise = run_sensor_fusion_simulation(
        circle,
        servo_alpha=1.0,
        encoder_backlash_deg=0.0,
        encoder_bias_deg=(0.0, 0.0),
        link_tolerance_mm=0.0,
        nib_flex_mm=0.0,
        vib_std_mm=0.0,
        sensor_mode="fused",
        seed=7,
    )
    assert np.allclose(zero_noise["open_loop_xy"][0], zero_noise["ref_xy"][0])
    assert zero_noise["rmse_open_loop_mm"] < 0.25

    fused = run_sensor_fusion_simulation(
        circle,
        sensor_mode="fused",
        ultrasonic_outlier_prob=0.08,
        seed=7,
    )
    enc_only = run_sensor_fusion_simulation(
        circle,
        sensor_mode="encoder_only",
        seed=7,
    )

    assert fused["rmse_tracking_mm"] < fused["rmse_open_loop_mm"] * 0.5
    # Fused beats biased encoder-only due to unbiased 40 Hz ultrasonic anchor
    assert fused["rmse_tracking_mm"] < enc_only["rmse_tracking_mm"]
    assert fused["us_rejected_outliers"] > 0


def test_robot_arm_urdf_valid_xml_and_dual_shoulder_offsets() -> None:
    urdf_path = REPO_ROOT / "path_simulation/robot_arm.urdf"
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    assert root.tag == "robot"

    joints = {j.attrib["name"]: j for j in root.findall("joint")}
    for expected in [
        "left_shoulder_joint",
        "left_elbow_joint",
        "right_shoulder_joint",
        "right_elbow_joint",
    ]:
        assert expected in joints

    left_xyz = [float(v) for v in joints["left_shoulder_joint"].find("origin").attrib["xyz"].split()]
    right_xyz = [float(v) for v in joints["right_shoulder_joint"].find("origin").attrib["xyz"].split()]
    assert np.isclose(left_xyz[0], -0.05)
    assert np.isclose(right_xyz[0], 0.05)
    # Coplanar upper arms
    assert np.isclose(left_xyz[2], right_xyz[2])
