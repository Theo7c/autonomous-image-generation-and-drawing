"""
ik_solver.py

Dual-Shoulder 5-Bar Planar Parallel Linkage Kinematics (Physical Build Spec):
  - Right Shoulder Servo (STS3215 ID 1): (+d, 0) = (+50.0, 0.0) mm
  - Left  Shoulder Servo (STS3215 ID 2): (-d, 0) = (-50.0, 0.0) mm
  - Base Link Length: 2d = 100.0 mm
  - Upper Arm Lengths: L1 = 180.0 mm (coplanar)
  - Forearm Lengths  : L2 = 180.0 mm
  - A4 Landscape Paper: 297.0 x 210.0 mm centered on x = 0, offset along +Y

Provides:
  1. `map_path_to_workspace`: maps arbitrary 2D drawing paths onto printable A4 bounds.
  2. `solve_dual_shoulder_ik`: exact elbow-outward IK for both chains with reachability
     and singularity validation.
  3. `forward_kinematics_chains`: full 4-joint FK returning both pen endpoints and elbows.
  4. `forward_kinematics_5bar_from_shoulders`: exact closed-chain FK using ONLY the two
     actuated shoulder angles (as read from the STS3215 12-bit magnetic encoders).
  5. STS3215 12-bit encoder tick <-> radian conversion helpers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Mechanical parameters (millimetres) matching docs/hardware_architecture.md
L1_MM: float = 180.0
L2_MM: float = 180.0
SHOULDER_HALF_SPAN_MM: float = 50.0  # d = 50 mm -> 2d = 100 mm between motor shafts

A4_WIDTH_MM: float = 297.0
A4_HEIGHT_MM: float = 210.0
# Placing A4 stops at y_offset = 115 mm with 20 mm border (printable y in [135, 305] mm)
# keeps the entire printable box strictly above the y = 124.5 mm Type-II parallel
# singularity (transmission angle in [55.9, 173.5] deg, max reach 353.4 < 360 mm).
DEFAULT_BORDER_MM: float = 20.0
DEFAULT_Y_OFFSET_MM: float = 115.0

# Feetech STS3215 12-bit magnetic encoder parameters
STS3215_TICKS_PER_REV: int = 4096
STS3215_MIDPOINT_TICK: int = 2048


def angle_to_sts3215_ticks(angle_rad: np.ndarray | float) -> np.ndarray | int:
    """Converts joint angle in radians (0 rad -> midpoint 2048) to STS3215 12-bit ticks."""
    ticks = np.round(STS3215_MIDPOINT_TICK + (np.asarray(angle_rad) / (2.0 * np.pi)) * STS3215_TICKS_PER_REV)
    ticks = np.mod(ticks.astype(np.int64), STS3215_TICKS_PER_REV)
    return int(ticks) if np.ndim(angle_rad) == 0 else ticks


def sts3215_ticks_to_angle(ticks: np.ndarray | int) -> np.ndarray | float:
    """Converts STS3215 12-bit encoder ticks back to radians in [-pi, pi)."""
    diff = (np.asarray(ticks, dtype=float) - STS3215_MIDPOINT_TICK)
    # Wrap shortest signed offset into [-2048, 2048)
    wrapped = ((diff + STS3215_MIDPOINT_TICK) % STS3215_TICKS_PER_REV) - STS3215_MIDPOINT_TICK
    rad = wrapped * (2.0 * np.pi / STS3215_TICKS_PER_REV)
    return float(rad) if np.ndim(ticks) == 0 else rad


def _resample_2d_uniform(coords: np.ndarray, num_points: int) -> np.ndarray:
    """Uniformly resamples an (M, 2) polyline by arc length to `num_points` waypoints."""
    pts = np.asarray(coords, dtype=float)
    if len(pts) < 2 or num_points <= 1:
        return pts
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate(([True], seg_lens > 1e-12))
    pts = pts[keep]
    if len(pts) < 2:
        return np.repeat(pts[:1], num_points, axis=0)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = cum_len[-1]
    s_new = np.linspace(0.0, total_len, int(num_points))
    x_new = np.interp(s_new, cum_len, pts[:, 0])
    y_new = np.interp(s_new, cum_len, pts[:, 1])
    return np.column_stack((x_new, y_new))


def map_path_to_workspace(
    raw_coords: np.ndarray,
    paper_width: float = A4_WIDTH_MM,
    paper_height: float = A4_HEIGHT_MM,
    border: float = DEFAULT_BORDER_MM,
    y_offset: float = DEFAULT_Y_OFFSET_MM,
    num_waypoints: int | None = None,
) -> np.ndarray:
    """
    Normalizes, aspect-preserving scales, and centers a 2D drawing path onto
    the printable A4 workspace offset forward along +Y (in millimetres).

    Args:
        raw_coords: Input trajectory array of shape (N, 2) or complex (N,).
        paper_width: Sheet width along X in mm (default 297.0).
        paper_height: Sheet height along Y in mm (default 210.0).
        border: Margin inside the paper edges in mm (default 10.0).
        y_offset: Distance from the shoulder axis (y = 0) to the bottom edge of
            the paper in mm (default 80.0).
        num_waypoints: Optional arc-length resampling target count.

    Returns:
        Workspace coordinates array of shape (M, 2) in millimetres.
    """
    pts = np.asarray(raw_coords)
    if np.iscomplexobj(pts):
        pts = np.column_stack((np.real(pts), np.imag(pts)))
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("raw_coords must have shape (N, 2) with N >= 2.")

    if num_waypoints is not None and len(pts) != num_waypoints:
        pts = _resample_2d_uniform(pts, num_waypoints)

    min_x, min_y = float(pts[:, 0].min()), float(pts[:, 1].min())
    norm_x = pts[:, 0] - min_x
    norm_y = pts[:, 1] - min_y

    span_x = max(float(norm_x.max()), 1e-6)
    span_y = max(float(norm_y.max()), 1e-6)

    printable_w = paper_width - 2.0 * border
    printable_h = paper_height - 2.0 * border
    scale = min(printable_w / span_x, printable_h / span_y)

    scaled_x = norm_x * scale
    scaled_y = norm_y * scale

    # Center horizontally around x = 0 and vertically inside the printable box
    mapped_x = scaled_x - (float(scaled_x.max()) / 2.0)
    y_pad = (printable_h - float(scaled_y.max())) / 2.0
    mapped_y = scaled_y + y_offset + border + y_pad
    return np.column_stack((mapped_x, mapped_y))


def solve_dual_shoulder_ik(
    coords_mm: np.ndarray,
    L1: float = L1_MM,
    L2: float = L2_MM,
    d: float = SHOULDER_HALF_SPAN_MM,
    strict: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Computes exact inverse kinematics for the symmetric Dual-Shoulder 5-Bar
    planar parallel manipulator (elbow-outward configuration):
      - Right chain mounted at (+d, 0), elbow bends right/outward (q_r2 >= 0)
      - Left  chain mounted at (-d, 0), elbow bends left/outward  (q_l2 <= 0)

    Args:
        coords_mm: Target pen positions of shape (N, 2) in millimetres.
        L1: Upper arm length in mm (default 180.0).
        L2: Forearm length in mm (default 180.0).
        d: Half-spacing between the two shoulder shafts in mm (default 50.0).
        strict: If True, raises ValueError if any waypoint lies outside the
            reachable annulus of either chain.

    Returns:
        Tuple of:
          - `joints`: ndarray of shape (N, 4) with columns
            `[right_shoulder, right_elbow, left_shoulder, left_elbow]` in radians.
          - `diagnostics`: dict with max reach, min clearance, FK errors, and
            minimum transmission angle in degrees.
    """
    pts = np.asarray(coords_mm, dtype=float)
    single_pt = pts.ndim == 1
    if single_pt:
        pts = pts[None, :]

    x = pts[:, 0]
    y = pts[:, 1]

    r_min = abs(L1 - L2) + 1e-6
    r_max = L1 + L2 - 1e-6

    # --- Right chain: relative to (+d, 0), elbow-right (q_r2 >= 0) ---
    dx_r = x - d
    dy_r = y
    r_r_sq = dx_r ** 2 + dy_r ** 2
    r_r = np.sqrt(r_r_sq)

    # --- Left chain: relative to (-d, 0), elbow-left (q_l2 <= 0) ---
    dx_l = x + d
    dy_l = y
    r_l_sq = dx_l ** 2 + dy_l ** 2
    r_l = np.sqrt(r_l_sq)

    max_reach = float(max(r_r.max(), r_l.max()))
    min_reach = float(min(r_r.min(), r_l.min()))

    if strict:
        if max_reach > r_max:
            raise ValueError(
                f"Target path exceeds 5-bar max reach ({max_reach:.2f} mm > {r_max:.2f} mm). "
                "Adjust paper offset/border or link lengths."
            )
        if min_reach < r_min:
            raise ValueError(
                f"Target path enters 5-bar inner dead zone ({min_reach:.2f} mm < {r_min:.2f} mm)."
            )

    cos_qr2 = np.clip((r_r_sq - L1 ** 2 - L2 ** 2) / (2.0 * L1 * L2), -1.0, 1.0)
    q_r2 = np.arccos(cos_qr2)  # [0, pi], elbow outward right
    q_r1 = np.arctan2(dy_r, dx_r) - np.arctan2(L2 * np.sin(q_r2), L1 + L2 * np.cos(q_r2))

    cos_ql2 = np.clip((r_l_sq - L1 ** 2 - L2 ** 2) / (2.0 * L1 * L2), -1.0, 1.0)
    q_l2 = -np.arccos(cos_ql2)  # [-pi, 0], elbow outward left
    q_l1 = np.arctan2(dy_l, dx_l) - np.arctan2(L2 * np.sin(q_l2), L1 + L2 * np.cos(q_l2))

    joints = np.column_stack((q_r1, q_r2, q_l1, q_l2))

    # Closed-loop FK & transmission-angle verification
    fk = forward_kinematics_chains(joints, L1=L1, L2=L2, d=d)
    right_err = float(np.max(np.linalg.norm(fk["pen_right"] - pts, axis=1)))
    left_err = float(np.max(np.linalg.norm(fk["pen_left"] - pts, axis=1)))
    closure_err = float(np.max(np.linalg.norm(fk["pen_right"] - fk["pen_left"], axis=1)))

    # Distal forearm transmission angle (angle between the two forearms at pen hinge)
    v_r = fk["elbow_right"] - fk["pen_right"]
    v_l = fk["elbow_left"] - fk["pen_left"]
    cos_trans = np.clip(
        np.sum(v_r * v_l, axis=1) / np.maximum(np.linalg.norm(v_r, axis=1) * np.linalg.norm(v_l, axis=1), 1e-12),
        -1.0,
        1.0,
    )
    trans_deg = np.degrees(np.arccos(cos_trans))

    diagnostics = {
        "max_chain_radius_mm": max_reach,
        "min_chain_radius_mm": min_reach,
        "reach_margin_mm": float((L1 + L2) - max_reach),
        "right_fk_max_error_mm": right_err,
        "left_fk_max_error_mm": left_err,
        "loop_closure_max_error_mm": closure_err,
        "min_transmission_angle_deg": float(np.min(trans_deg)),
        "max_transmission_angle_deg": float(np.max(trans_deg)),
    }

    if single_pt:
        return joints[0], diagnostics
    return joints, diagnostics


def forward_kinematics_chains(
    joints: np.ndarray,
    L1: float = L1_MM,
    L2: float = L2_MM,
    d: float = SHOULDER_HALF_SPAN_MM,
) -> dict[str, np.ndarray]:
    """
    Computes Cartesian elbow and pen-tip coordinates for both the right (+d, 0)
    and left (-d, 0) kinematic chains given `[q_r1, q_r2, q_l1, q_l2]` in radians.
    """
    q = np.asarray(joints, dtype=float)
    single = q.ndim == 1
    if single:
        q = q[None, :]

    q_r1, q_r2, q_l1, q_l2 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    elbow_r = np.column_stack((d + L1 * np.cos(q_r1), L1 * np.sin(q_r1)))
    pen_r = elbow_r + np.column_stack((L2 * np.cos(q_r1 + q_r2), L2 * np.sin(q_r1 + q_r2)))

    elbow_l = np.column_stack((-d + L1 * np.cos(q_l1), L1 * np.sin(q_l1)))
    pen_l = elbow_l + np.column_stack((L2 * np.cos(q_l1 + q_l2), L2 * np.sin(q_l1 + q_l2)))

    out = {
        "elbow_right": elbow_r[0] if single else elbow_r,
        "elbow_left": elbow_l[0] if single else elbow_l,
        "pen_right": pen_r[0] if single else pen_r,
        "pen_left": pen_l[0] if single else pen_l,
    }
    return out


def forward_kinematics_5bar_from_shoulders(
    q_r1: np.ndarray | float,
    q_l1: np.ndarray | float,
    L1: float = L1_MM,
    L2: float = L2_MM,
    d: float = SHOULDER_HALF_SPAN_MM,
) -> np.ndarray:
    """
    Exact closed-chain 5-bar forward kinematics using ONLY the two actuated
    shoulder angles `(q_r1, q_l1)` read from the STS3215 magnetic encoders.

    Computes the distal (+Y working branch) circle-circle intersection of the
    two passive forearms of length `L2` anchored at the left and right elbows.

    Returns:
        Pen-tip `(x, y)` coordinates in mm: shape `(2,)` for scalar inputs or
        `(N, 2)` for array inputs.
    """
    scalar = np.ndim(q_r1) == 0 and np.ndim(q_l1) == 0
    qr = np.atleast_1d(np.asarray(q_r1, dtype=float))
    ql = np.atleast_1d(np.asarray(q_l1, dtype=float))

    el_x = -d + L1 * np.cos(ql)
    el_y = L1 * np.sin(ql)
    er_x = d + L1 * np.cos(qr)
    er_y = L1 * np.sin(qr)

    vx = er_x - el_x
    vy = er_y - el_y
    dist = np.hypot(vx, vy)
    safe_dist = np.maximum(dist, 1e-9)

    half_d = 0.5 * dist
    h_sq = np.maximum(0.0, L2 ** 2 - half_d ** 2)
    h = np.sqrt(h_sq)

    mid_x = 0.5 * (el_x + er_x)
    mid_y = 0.5 * (el_y + er_y)

    # Unit normal pointing toward the +Y distal workspace side of (E_L -> E_R)
    nx_vec = -vy / safe_dist
    ny_vec = vx / safe_dist

    px = mid_x + h * nx_vec
    py = mid_y + h * ny_vec
    pts = np.column_stack((px, py))
    return pts[0] if scalar else pts


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Map a 2D drawing trajectory onto A4 paper and solve Dual-Shoulder 5-Bar IK."
    )
    parser.add_argument(
        "input_npy",
        nargs="?",
        default="data/sample_paths/frieren_path.npy",
        help="Path to input (N, 2) `.npy` drawing trajectory.",
    )
    parser.add_argument(
        "-o",
        "--output-npy",
        default="outputs/trajectory_angles.npy",
        help="Output `.npy` file for 4-joint angles `[q_r1, q_r2, q_l1, q_l2]` in radians.",
    )
    parser.add_argument(
        "--waypoints",
        type=int,
        default=None,
        help="Optional uniform resampling count for servo streaming.",
    )
    parser.add_argument("--d-half", type=float, default=SHOULDER_HALF_SPAN_MM, help="Shoulder half-span d (mm).")
    parser.add_argument("--l1", type=float, default=L1_MM, help="Upper arm length L1 (mm).")
    parser.add_argument("--l2", type=float, default=L2_MM, help="Forearm length L2 (mm).")
    parser.add_argument("--y-offset", type=float, default=DEFAULT_Y_OFFSET_MM, help="Paper +Y offset (mm).")
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    raw_coords = np.load(args.input_npy)
    coords_mm = map_path_to_workspace(
        raw_coords,
        y_offset=args.y_offset,
        num_waypoints=args.waypoints,
    )
    joints, diag = solve_dual_shoulder_ik(coords_mm, L1=args.l1, L2=args.l2, d=args.d_half)

    out_path = Path(args.output_npy)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, joints)

    print(f"Dual-Shoulder 5-Bar IK complete ({len(joints)} waypoints, d=+/-{args.d_half:.1f} mm)")
    print(f"  X span: [{coords_mm[:, 0].min():.1f}, {coords_mm[:, 0].max():.1f}] mm")
    print(f"  Y span: [{coords_mm[:, 1].min():.1f}, {coords_mm[:, 1].max():.1f}] mm")
    print(f"  Right shoulder: [{np.degrees(joints[:, 0].min()):.1f}, {np.degrees(joints[:, 0].max()):.1f}] deg")
    print(f"  Left  shoulder: [{np.degrees(joints[:, 2].min()):.1f}, {np.degrees(joints[:, 2].max()):.1f}] deg")
    print(f"  Max FK error  : {max(diag['right_fk_max_error_mm'], diag['left_fk_max_error_mm']):.2e} mm")
    print(f"  Loop closure  : {diag['loop_closure_max_error_mm']:.2e} mm")
    print(f"  Min trans ang : {diag['min_transmission_angle_deg']:.1f} deg")
    print(f"Saved joint trajectory to '{out_path}'")


if __name__ == "__main__":
    main()
