"""
visualizer.py

Pure-Python Dual-Shoulder 5-Bar Planar Drawing Robot Visualizer (no ROS 2
required). Renders the stationary baseboard, A4 paper sheet, both shoulder
servos at (+/-50, 0) mm, upper arms, passive elbows, forearms, live pen ink
trail, and ultrasonic RX_L / RX_R ToF trilateration rays at (+/-100, 0) mm.

Exports both high-resolution static snapshots (PNG) and smooth animated GIFs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

try:
    from .ik_solver import (
        A4_HEIGHT_MM,
        A4_WIDTH_MM,
        DEFAULT_Y_OFFSET_MM,
        L1_MM,
        L2_MM,
        SHOULDER_HALF_SPAN_MM,
        forward_kinematics_chains,
        map_path_to_workspace,
        solve_dual_shoulder_ik,
    )
    from .ultrasonic import RX_HALF_SPAN_MM
except ImportError:
    from ik_solver import (
        A4_HEIGHT_MM,
        A4_WIDTH_MM,
        DEFAULT_Y_OFFSET_MM,
        L1_MM,
        L2_MM,
        SHOULDER_HALF_SPAN_MM,
        forward_kinematics_chains,
        map_path_to_workspace,
        solve_dual_shoulder_ik,
    )
    from ultrasonic import RX_HALF_SPAN_MM


def _setup_robot_axes(
    ax: plt.Axes,
    d: float = SHOULDER_HALF_SPAN_MM,
    rx_b: float = RX_HALF_SPAN_MM,
    y_offset: float = DEFAULT_Y_OFFSET_MM,
    title: str = "Dual-Shoulder 5-Bar Drawing Robot",
) -> None:
    """Draws static hardware elements: baseboard, A4 sheet, servos, and ultrasonic RX mounts."""
    ax.set_facecolor("#f7fafc")
    # Baseboard outline
    ax.add_patch(
        Rectangle((-185, -30), 370, 385, facecolor="#edf2f7", edgecolor="#cbd5e0", linewidth=1.2, zorder=0)
    )
    # A4 landscape paper
    ax.add_patch(
        Rectangle(
            (-A4_WIDTH_MM / 2.0, y_offset),
            A4_WIDTH_MM,
            A4_HEIGHT_MM,
            facecolor="white",
            edgecolor="#718096",
            linewidth=1.4,
            zorder=1,
        )
    )
    # Base link between shoulder servos
    ax.plot([-d, d], [0.0, 0.0], color="#4a5568", linewidth=4.0, zorder=2)
    ax.scatter([-d, d], [0.0, 0.0], c="#2d3748", s=70, zorder=6, label="STS3215 Shoulders (±50 mm)")
    # Ultrasonic RX mounts
    ax.scatter([-rx_b, rx_b], [0.0, 0.0], c="#2f855a", marker="s", s=65, zorder=6, label="HC-SR04 RX (±100 mm)")

    ax.set_xlim(-210, 210)
    ax.set_ylim(-40, 365)
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)


def plot_five_bar_snapshot(
    joints: np.ndarray,
    save_path: str | Path,
    frame_idx: int | None = None,
    L1: float = L1_MM,
    L2: float = L2_MM,
    d: float = SHOULDER_HALF_SPAN_MM,
    rx_b: float = RX_HALF_SPAN_MM,
    title: str = "Dual-Shoulder 5-Bar Linkage & Ultrasonic Trilateration",
) -> Path:
    """Saves a high-resolution static snapshot showing the completed drawing and linkage pose."""
    fk = forward_kinematics_chains(joints, L1=L1, L2=L2, d=d)
    pen = fk["pen_right"]
    idx = len(joints) // 2 if frame_idx is None else int(np.clip(frame_idx, 0, len(joints) - 1))

    fig, ax = plt.subplots(figsize=(8.0, 7.2), facecolor="white")
    _setup_robot_axes(ax, d=d, rx_b=rx_b, title=title)

    # Full drawn path
    ax.plot(pen[:, 0], pen[:, 1], color="#1a202c", linewidth=1.6, zorder=3, label="One-Line Pen Trail")

    # Arms at `idx`
    el = fk["elbow_left"][idx]
    er = fk["elbow_right"][idx]
    p = pen[idx]

    ax.plot([-d, el[0], p[0]], [0.0, el[1], p[1]], color="#2b6cb0", linewidth=4.0, solid_capstyle="round", zorder=5, label="Left Chain (ID 2)")
    ax.plot([d, er[0], p[0]], [0.0, er[1], p[1]], color="#dd6b20", linewidth=4.0, solid_capstyle="round", zorder=5, label="Right Chain (ID 1)")
    ax.scatter([el[0], er[0]], [el[1], er[1]], c="#a0aec0", edgecolors="#2d3748", s=55, zorder=7)
    ax.scatter([p[0]], [p[1]], c="#e53e3e", s=75, zorder=8, label="Pen Carriage + TX")

    # Ultrasonic ToF rays
    ax.plot([-rx_b, p[0]], [0.0, p[1]], color="#38a169", linestyle="--", linewidth=1.4, alpha=0.8, zorder=4, label="Ultrasonic ToF Rays")
    ax.plot([rx_b, p[0]], [0.0, p[1]], color="#38a169", linestyle="--", linewidth=1.4, alpha=0.8, zorder=4)

    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved 5-bar linkage snapshot to '{out}'")
    return out


def animate_five_bar_drawing(
    joints: np.ndarray,
    save_path: str | Path,
    num_frames: int = 120,
    fps: int = 24,
    L1: float = L1_MM,
    L2: float = L2_MM,
    d: float = SHOULDER_HALF_SPAN_MM,
    rx_b: float = RX_HALF_SPAN_MM,
    title: str = "Dual-Shoulder 5-Bar Autonomous Drawing",
) -> Path:
    """Renders an animated GIF of the 5-bar linkage tracing the drawing with live ultrasonic rays."""
    fk = forward_kinematics_chains(joints, L1=L1, L2=L2, d=d)
    pen = fk["pen_right"]
    el_all = fk["elbow_left"]
    er_all = fk["elbow_right"]

    frame_indices = np.unique(np.linspace(0, len(joints) - 1, max(10, int(num_frames)), dtype=int))

    fig, ax = plt.subplots(figsize=(6.8, 6.2), facecolor="white")
    _setup_robot_axes(ax, d=d, rx_b=rx_b, title=title)

    # Faint target preview
    ax.plot(pen[:, 0], pen[:, 1], color="#cbd5e0", linewidth=1.0, zorder=2)

    (trail_line,) = ax.plot([], [], color="#1a202c", linewidth=1.8, zorder=3, label="Drawn Ink")
    (left_arm_line,) = ax.plot([], [], color="#2b6cb0", linewidth=3.8, solid_capstyle="round", zorder=5, label="Left Arm")
    (right_arm_line,) = ax.plot([], [], color="#dd6b20", linewidth=3.8, solid_capstyle="round", zorder=5, label="Right Arm")
    (ray_l_line,) = ax.plot([], [], color="#38a169", linestyle="--", linewidth=1.2, alpha=0.75, zorder=4, label="Ultrasonic ToF")
    (ray_r_line,) = ax.plot([], [], color="#38a169", linestyle="--", linewidth=1.2, alpha=0.75, zorder=4)
    (elbows_pts,) = ax.plot([], [], "o", color="#a0aec0", markeredgecolor="#2d3748", markersize=6, zorder=7)
    (pen_pt,) = ax.plot([], [], "o", color="#e53e3e", markersize=7.5, zorder=8)
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    def _update(frame_pos: int):
        idx = int(frame_indices[frame_pos])
        el = el_all[idx]
        er = er_all[idx]
        p = pen[idx]

        trail_line.set_data(pen[: idx + 1, 0], pen[: idx + 1, 1])
        left_arm_line.set_data([-d, el[0], p[0]], [0.0, el[1], p[1]])
        right_arm_line.set_data([d, er[0], p[0]], [0.0, er[1], p[1]])
        ray_l_line.set_data([-rx_b, p[0]], [0.0, p[1]])
        ray_r_line.set_data([rx_b, p[0]], [0.0, p[1]])
        elbows_pts.set_data([el[0], er[0]], [el[1], er[1]])
        pen_pt.set_data([p[0]], [p[1]])
        return trail_line, left_arm_line, right_arm_line, ray_l_line, ray_r_line, elbows_pts, pen_pt

    anim = FuncAnimation(fig, _update, frames=len(frame_indices), blit=True, interval=int(1000 / fps))
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved 5-bar drawing animation to '{out}'")
    return out


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize Dual-Shoulder 5-Bar robot drawing without ROS 2.")
    parser.add_argument(
        "input_npy",
        nargs="?",
        default="data/sample_paths/frieren_path.npy",
        help="Input 2D path `.npy` or solved 4-joint angles `.npy`.",
    )
    parser.add_argument("--snapshot", default="outputs/five_bar_snapshot.png", help="Output static PNG path.")
    parser.add_argument("--gif", default="outputs/five_bar_drawing.gif", help="Output animated GIF path.")
    parser.add_argument("--frames", type=int, default=100, help="Number of GIF animation frames.")
    return parser


if __name__ == "__main__":
    args = _build_cli().parse_args()
    arr = np.load(args.input_npy)
    if arr.ndim == 2 and arr.shape[1] == 4:
        joints = arr
    else:
        coords_mm = map_path_to_workspace(arr, num_waypoints=800)
        joints, _ = solve_dual_shoulder_ik(coords_mm)
    plot_five_bar_snapshot(joints, args.snapshot)
    animate_five_bar_drawing(joints, args.gif, num_frames=args.frames)
