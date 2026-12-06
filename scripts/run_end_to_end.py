#!/usr/bin/env python3
"""
run_end_to_end.py

Unified End-to-End Autonomous Drawing Pipeline CLI:
  1. Input: Local raster sketch PNG/JPG, Google Quick, Draw! category + index,
     or an existing 2D `.npy` path.
  2. One-Line Generation (`path_generation`): Lee thinning -> Rutovitz CN ->
     RDP -> Double MST -> Chinese Postman -> Uniform Resample -> DFT Truncation
     (explicit `--k`, trained regressor `--k-model`, or Hausdorff accuracy target).
  3. Dual-Shoulder 5-Bar IK (`path_simulation.ik_solver`): maps trajectory onto
     A4 paper and solves 4-joint angles (`trajectory_angles.npy` for ROS 2 RViz2).
  4. Multi-Rate Control Sim (`path_simulation.trajectory_sim`): runs 100 Hz
     STS3215 encoder FK + 40 Hz HC-SR04 ultrasonic ToF Kalman + PID tracking.
  5. Pure-Python Visualization (`path_simulation.visualizer`): exports a
     high-res static linkage snapshot and animated GIF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Allow direct invocation via `python3 scripts/run_end_to_end.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import numpy as np

from k_selection.feature_extractor import extract_pre_fourier_features
from k_selection.quickdraw_loader import fetch_quickdraw_category, render_quickdraw_sketch
from k_selection.train_k_regressor import predict_optimal_k
from path_generation import fourier_reconstruction as fourier
from path_generation.double_mst import double_mst_bridging
from path_generation.full_pipeline import save_reconstruction_image
from path_generation.graph_formulation import build_graph_from_image, load_and_scale_image, run_thinning
from path_generation.route_mapping import chinese_postman
from path_simulation.ik_solver import map_path_to_workspace, solve_dual_shoulder_ik
from path_simulation.trajectory_sim import (
    plot_sensor_fusion_comparison,
    run_sensor_fusion_simulation,
)
from path_simulation.visualizer import animate_five_bar_drawing, plot_five_bar_snapshot


def run_end_to_end(
    output_dir: str | Path,
    image_path: str | Path | None = None,
    quickdraw_category: str | None = None,
    quickdraw_index: int = 0,
    input_npy: str | Path | None = None,
    k: int | None = 75,
    k_model_path: str | Path | None = None,
    accuracy_target: float | None = None,
    n_samples: int = 10000,
    waypoints: int = 800,
    gif_frames: int = 90,
    use_canny: bool = False,
    canny_low: int | None = None,
    canny_high: int | None = None,
) -> dict:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict = {"output_dir": str(out_root)}

    # 1. Resolve input source -> 2D trajectory
    if input_npy is not None:
        raw_trajectory = np.load(input_npy)
        stem = Path(input_npy).stem
        summary["source"] = str(input_npy)
    else:
        if quickdraw_category is not None:
            records = fetch_quickdraw_category(
                category=quickdraw_category,
                count=quickdraw_index + 1,
                recognized_only=True,
            )
            rec = records[quickdraw_index]
            stem = f"{quickdraw_category.lower().replace(' ', '_')}_{quickdraw_index}"
            resolved_img = out_root / f"{stem}_input.png"
            render_quickdraw_sketch(rec["drawing"], save_path=resolved_img)
            stroke_w = 6.0
        elif image_path is not None:
            resolved_img = Path(image_path)
            stem = resolved_img.stem
            stroke_w = 10.0
        else:
            raise ValueError("Provide one of --image, --quickdraw-category, or --input-npy.")

        summary["source_image"] = str(resolved_img)

        # Steps 1-3
        binary_mask, _, _ = load_and_scale_image(
            str(resolved_img),
            input_stroke_width=stroke_w,
            target_stroke_width=stroke_w,
            use_canny=use_canny,
            canny_low=canny_low,
            canny_high=canny_high,
        )
        skeleton = run_thinning(binary_mask, method="lee")
        base_graph, _, canvas_diag, _ = build_graph_from_image(
            str(resolved_img),
            input_stroke_width=stroke_w,
            target_stroke_width=stroke_w,
            use_canny=use_canny,
            canny_low=canny_low,
            canny_high=canny_high,
        )
        bridged = double_mst_bridging(base_graph, canvas_diag=canvas_diag)
        cpp = chinese_postman(bridged, canvas_diag=canvas_diag)
        raw_polyline = cpp["polyline"]

        # Step 4: Uniform resample + forward DFT
        original_z = fourier.resample_polyline_uniform(raw_polyline, n_samples=n_samples)
        coeffs, _ = fourier.forward_fourier(original_z)

        features = extract_pre_fourier_features(
            binary_mask=binary_mask,
            skeleton=skeleton,
            canvas_diag=canvas_diag,
            base_graph=base_graph,
            bridged_graph=bridged,
            euler_graph=cpp["euler_graph"],
            route=cpp["route"],
            raw_polyline=raw_polyline,
            route_descriptors=cpp["descriptors"],
            fourier_coeffs=coeffs,
        )
        summary["pre_fourier_features"] = features

        # Choose K: trained regressor > accuracy target > explicit K
        if k_model_path is not None:
            bundle = joblib.load(k_model_path)
            chosen_k, pred_score = predict_optimal_k(bundle, features)
            summary["k_selection_method"] = f"regressor ({bundle['best_model_name']}, pred_score={pred_score:.1f})"
            res = fourier.reconstruct_for_k_values(coeffs, original_z, [chosen_k])[0]
        elif accuracy_target is not None:
            summary["k_selection_method"] = f"hausdorff_target ({accuracy_target})"
            res = fourier.reconstruct_for_accuracy_thresholds(
                coeffs, original_z, accuracy_thresholds=accuracy_target
            )[0]
        else:
            chosen_k = int(k if k is not None else 75)
            summary["k_selection_method"] = f"explicit_k ({chosen_k})"
            res = fourier.reconstruct_for_k_values(coeffs, original_z, [chosen_k])[0]

        raw_trajectory = res["coords_xy"]
        summary["fourier_k"] = int(res["k"])
        summary["achieved_accuracy"] = float(res["achieved_accuracy"])
        summary["smoothness"] = float(res["smoothness"])

        recon_png = out_root / f"{stem}_oneline_K{res['k']}.png"
        save_reconstruction_image(
            coords_xy=raw_trajectory,
            save_path=str(recon_png),
            target_accuracy=round(res["achieved_accuracy"], 4),
            k_val=int(res["k"]),
            figsize=(6, 6),
            dpi=200,
        )
        summary["oneline_png"] = str(recon_png)

    # 2. Dual-Shoulder 5-Bar Workspace Mapping & IK
    coords_mm = map_path_to_workspace(raw_trajectory, num_waypoints=waypoints)
    joints, ik_diag = solve_dual_shoulder_ik(coords_mm)
    angles_npy = out_root / "trajectory_angles.npy"
    np.save(angles_npy, joints)
    summary["trajectory_angles_npy"] = str(angles_npy)
    summary["ik_diagnostics"] = ik_diag

    # 3. Multi-Rate Sensor Fusion (100 Hz Encoder FK + 40 Hz Ultrasonic ToF) Kalman + PID Sim
    fused = run_sensor_fusion_simulation(coords_mm, sensor_mode="fused", seed=42)
    enc_only = run_sensor_fusion_simulation(coords_mm, sensor_mode="encoder_only", seed=42)
    us_only = run_sensor_fusion_simulation(coords_mm, sensor_mode="ultrasonic_only", seed=42)

    tracking_png = out_root / f"{stem}_sensor_fusion_tracking.png"
    plot_sensor_fusion_comparison(fused, enc_only, us_only, tracking_png)
    summary["tracking_plot"] = str(tracking_png)
    summary["tracking_metrics_mm"] = {
        "open_loop_rmse": fused["rmse_open_loop_mm"],
        "ultrasonic_only_rmse": us_only["rmse_tracking_mm"],
        "encoder_only_rmse": enc_only["rmse_tracking_mm"],
        "fused_kf_pid_rmse": fused["rmse_tracking_mm"],
        "us_outliers_gated": fused["us_rejected_outliers"],
        "us_total_pings": fused["us_total_pings"],
    }

    # 4. Pure-Python 5-Bar Linkage Snapshot + Animated GIF
    snap_png = out_root / f"{stem}_5bar_snapshot.png"
    anim_gif = out_root / f"{stem}_5bar_drawing.gif"
    plot_five_bar_snapshot(joints, snap_png, title=f"Dual-Shoulder 5-Bar Robot — {stem}")
    animate_five_bar_drawing(
        joints, anim_gif, num_frames=gif_frames, title=f"Dual-Shoulder 5-Bar Drawing — {stem}"
    )
    summary["five_bar_snapshot"] = str(snap_png)
    summary["five_bar_gif"] = str(anim_gif)

    summary_json = out_root / "run_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEnd-to-end run complete! Summary written to '{summary_json}'")
    return summary


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified end-to-end pipeline: Sketch -> One-Line -> Dual-Shoulder 5-Bar IK -> Ultrasonic Kalman/PID -> GIF."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=str, help="Path to local input raster sketch.")
    src.add_argument("--quickdraw-category", type=str, help="Google Quick, Draw! category (e.g. 'hedgehog', 'cat').")
    src.add_argument("--input-npy", type=str, help="Existing 2D trajectory `.npy` (skips Steps 1-4).")

    parser.add_argument("--index", type=int, default=0, help="Sketch index within Quick, Draw! category (default 0).")
    parser.add_argument("--k", type=int, default=75, help="Explicit Fourier frequency cutoff K (default 75).")
    parser.add_argument("--k-model", type=str, default=None, help="Optional trained `.joblib` K-selector model.")
    parser.add_argument("--accuracy-target", type=float, default=None, help="Optional Hausdorff accuracy target.")
    parser.add_argument("--waypoints", type=int, default=800, help="Resampled 100 Hz waypoint count (default 800).")
    parser.add_argument("--gif-frames", type=int, default=90, help="Animated GIF frame count (default 90).")
    parser.add_argument(
        "--use-canny",
        action="store_true",
        help="Use bilateral filtering + Canny edge detection (for photos/logos).",
    )
    parser.add_argument("--canny-low", type=int, default=None, help="Optional lower Canny threshold.")
    parser.add_argument("--canny-high", type=int, default=None, help="Optional upper Canny threshold.")
    parser.add_argument("-o", "--output-dir", default="outputs/e2e_run", help="Output directory.")
    return parser


if __name__ == "__main__":
    cli = _build_cli().parse_args()
    run_end_to_end(
        output_dir=cli.output_dir,
        image_path=cli.image,
        quickdraw_category=cli.quickdraw_category,
        quickdraw_index=cli.index,
        input_npy=cli.input_npy,
        k=cli.k,
        k_model_path=cli.k_model,
        accuracy_target=cli.accuracy_target,
        waypoints=cli.waypoints,
        gif_frames=cli.gif_frames,
        use_canny=cli.use_canny,
        canny_low=cli.canny_low,
        canny_high=cli.canny_high,
    )
