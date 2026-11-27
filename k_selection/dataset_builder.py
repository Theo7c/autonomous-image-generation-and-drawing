"""
dataset_builder.py

End-to-end dataset generation pipeline for automated Fourier cutoff K selection:
  1. Fetches recognized sketches from Google Quick, Draw! (or loads local PNGs).
  2. Runs each sketch through Steps 1-3 (graph extraction, Double MST bridging,
     Chinese Postman Eulerian routing).
  3. Extracts comprehensive pre-Fourier features (`feature_extractor.py`).
  4. Sweeps a configurable set of Fourier cutoffs K (default 5 candidates:
     [15, 35, 75, 150, 300]) AND logs smoothness/accuracy percentile anchors.
  5. Saves clean individual PNGs, a side-by-side labeled contact sheet,
     `features.csv`, `k_variants.csv`, and `manifest.json` ready for Gemini
     1-100 multimodal judging (`gemini_judge.py`) and regression training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from path_generation.double_mst import double_mst_bridging
from path_generation import fourier_reconstruction as fourier
from path_generation.graph_formulation import (
    apply_rdp_to_graph,
    compute_rutovitz_crossing_number,
    extract_canonical_nodes,
    load_and_scale_image,
    merge_nearby_junctions,
    prune_whiskers_and_noise,
    run_thinning,
    trace_skeleton_to_graph,
)
from path_generation.route_mapping import chinese_postman

from .feature_extractor import extract_pre_fourier_features
from .quickdraw_loader import (
    DEFAULT_CATEGORIES,
    fetch_quickdraw_category,
    load_local_sketches,
    render_quickdraw_sketch,
)
from .tuberlin_loader import (
    DEFAULT_TUBERLIN_CATEGORIES,
    load_tuberlin_sketches,
)

# 5 diverse cutoffs spanning heavily smoothed to high-detail reconstructions
DEFAULT_K_VALUES: list[int] = [15, 35, 75, 150, 300]


def _save_clean_curve_png(
    coords_xy: np.ndarray,
    save_path: Path,
    line_width: float = 2.0,
    dpi: int = 120,
) -> None:
    """Saves a crisp, borderless black-on-white PNG of a 2D trajectory."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4.5, 4.5), facecolor="white")
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")
    ax.plot(
        coords_xy[:, 0],
        coords_xy[:, 1],
        color="black",
        linewidth=line_width,
        solid_capstyle="round",
    )
    ax.set_aspect("equal")
    ax.axis("off")
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def _save_contact_sheet(
    original_img_path: Path,
    raw_polyline: np.ndarray,
    variants: list[dict],
    save_path: Path,
    title: str,
) -> None:
    """Renders a single comparison contact sheet: Original + Raw Euler + all K variants."""
    n_panels = 2 + len(variants)
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows), facecolor="white")
    axes_flat = np.atleast_1d(axes).ravel()

    # Panel 0: Original sketch
    orig_arr = plt.imread(original_img_path)
    axes_flat[0].imshow(orig_arr, cmap="gray")
    axes_flat[0].set_title("Original Sketch", fontsize=10, fontweight="bold")
    axes_flat[0].axis("off")

    # Panel 1: Raw unsmoothed Eulerian polyline
    axes_flat[1].plot(raw_polyline[:, 0], raw_polyline[:, 1], "k-", linewidth=1.4)
    axes_flat[1].set_aspect("equal")
    axes_flat[1].set_title("Raw Eulerian Tour", fontsize=10, fontweight="bold")
    axes_flat[1].axis("off")

    # Remaining panels: K reconstructions
    for idx, var in enumerate(variants, start=2):
        ax = axes_flat[idx]
        xy = var["coords_xy"]
        ax.plot(xy[:, 0], xy[:, 1], "k-", linewidth=1.5)
        ax.set_aspect("equal")
        ax.set_title(
            f"K = {var['k']}\nAcc={var['achieved_accuracy']:.3f} | S={var['smoothness']:.3f}",
            fontsize=9,
        )
        ax.axis("off")

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, facecolor="white")
    plt.close(fig)


def process_single_sketch(
    image_path: str | Path,
    sketch_id: str,
    category: str,
    sketch_out_dir: str | Path,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    n_samples: int = 10000,
    compute_percentiles: bool = True,
    save_npy: bool = False,
    input_stroke_width: float = 6.0,
    target_stroke_width: float = 6.0,
) -> dict:
    """
    Runs a single raster sketch through Steps 1-3, extracts all pre-Fourier
    features, evaluates the Fourier reconstruction across `k_values`, and saves
    all candidate PNGs + a contact sheet.

    Returns:
        Dict with keys 'feature_row', 'variant_rows', and 'manifest_entry'.
    """
    image_path = Path(image_path)
    out_dir = Path(sketch_out_dir)
    variants_dir = out_dir / "k_variants"
    variants_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Binarisation, thinning, canonical nodes, tracing, RDP, refinement
    binary_mask, scale_factor, canvas_diag = load_and_scale_image(
        image_path=str(image_path),
        input_stroke_width=input_stroke_width,
        target_stroke_width=target_stroke_width,
    )
    skeleton = run_thinning(binary_mask, method="lee")

    d_euclid = 0.008 * canvas_diag
    d_edge_thresh = d_euclid * 2.5
    rdp_epsilon = 0.001 * canvas_diag
    whisker_thresh = 0.010 * canvas_diag
    min_comp_len = 0.015 * canvas_diag

    cn = compute_rutovitz_crossing_number(skeleton)
    nodes, node_types, node_grid, node_members = extract_canonical_nodes(
        skeleton, cn, merge_dist_work=d_euclid / scale_factor
    )
    raw_graph = trace_skeleton_to_graph(
        skeleton, nodes, node_types, node_grid, node_members, scale_factor
    )
    rdp_graph = apply_rdp_to_graph(raw_graph, epsilon=rdp_epsilon)
    contracted = merge_nearby_junctions(rdp_graph, d_edge_thresh=d_edge_thresh)
    base_graph = prune_whiskers_and_noise(
        contracted, whisker_thresh=whisker_thresh, min_comp_len=min_comp_len
    )

    if base_graph.number_of_nodes() == 0 or base_graph.number_of_edges() == 0:
        raise ValueError(f"Sketch '{sketch_id}' produced an empty graph after Step 1.")

    # Step 2: Double MST bridging
    bridged_graph = double_mst_bridging(base_graph, canvas_diag=canvas_diag)
    if not nx.is_connected(bridged_graph):
        raise RuntimeError(f"Sketch '{sketch_id}' could not be bridged into one component.")

    # Step 3: Chinese Postman & Eulerian circuit
    cpp = chinese_postman(bridged_graph, canvas_diag=canvas_diag)
    euler_graph = cpp["euler_graph"]
    route = cpp["route"]
    raw_polyline = cpp["polyline"]
    route_descriptors = cpp["descriptors"]

    raw_euler_png = out_dir / "raw_euler.png"
    _save_clean_curve_png(raw_polyline, raw_euler_png)

    # Step 4: Uniform resampling & forward DFT (pre-truncation)
    original_z = fourier.resample_polyline_uniform(raw_polyline, n_samples=n_samples)
    coeffs, _ = fourier.forward_fourier(original_z)

    # Extract all pre-Fourier characteristics
    features = extract_pre_fourier_features(
        binary_mask=binary_mask,
        skeleton=skeleton,
        canvas_diag=canvas_diag,
        base_graph=base_graph,
        bridged_graph=bridged_graph,
        euler_graph=euler_graph,
        route=route,
        raw_polyline=raw_polyline,
        route_descriptors=route_descriptors,
        fourier_coeffs=coeffs,
    )

    # Percentile anchors metadata (report Section 3.4)
    percentile_meta: dict = {}
    if compute_percentiles:
        k_list = list(k_values)
        percentile_meta = fourier.find_k_percentiles(
            coeffs, original_z, n_points=len(k_list), max_k=max(max(k_list), 400)
        )
        for i, pk in enumerate(percentile_meta["smoothness_percentile_ks"], start=1):
            features[f"smooth_pct_k_{i}"] = float(pk)
        for i, pk in enumerate(percentile_meta["accuracy_percentile_ks"], start=1):
            features[f"acc_pct_k_{i}"] = float(pk)

    # Sweep fixed K grid & save clean PNGs
    reconstructions = fourier.reconstruct_for_k_values(coeffs, original_z, k_values)
    variant_rows: list[dict] = []
    manifest_candidates: list[dict] = []

    for res in reconstructions:
        k_val = int(res["k"])
        img_path = variants_dir / f"k_{k_val:04d}.png"
        _save_clean_curve_png(res["coords_xy"], img_path)

        npy_path_str = ""
        if save_npy:
            npy_path = variants_dir / f"k_{k_val:04d}.npy"
            np.save(npy_path, res["coords_xy"])
            npy_path_str = str(npy_path)

        variant_rows.append({
            "sketch_id": sketch_id,
            "category": category,
            "k": k_val,
            "achieved_accuracy": float(res["achieved_accuracy"]),
            "smoothness": float(res["smoothness"]),
            "image_path": str(img_path),
            "npy_path": npy_path_str,
        })
        manifest_candidates.append({
            "k": k_val,
            "achieved_accuracy": float(res["achieved_accuracy"]),
            "smoothness": float(res["smoothness"]),
            "image_path": str(img_path),
        })

    contact_sheet_path = out_dir / "contact_sheet.png"
    _save_contact_sheet(
        original_img_path=image_path,
        raw_polyline=raw_polyline,
        variants=reconstructions,
        save_path=contact_sheet_path,
        title=f"{category} ({sketch_id}) — C={int(features['num_components'])}, L/D={features['tortuosity_len_to_diag']:.2f}",
    )

    feature_row = {
        "sketch_id": sketch_id,
        "category": category,
        "original_image_path": str(image_path),
        "raw_euler_path": str(raw_euler_png),
        "contact_sheet_path": str(contact_sheet_path),
        **features,
    }
    manifest_entry = {
        "sketch_id": sketch_id,
        "category": category,
        "original_image_path": str(image_path),
        "raw_euler_path": str(raw_euler_png),
        "contact_sheet_path": str(contact_sheet_path),
        "percentile_anchors": percentile_meta,
        "candidates": manifest_candidates,
    }
    return {
        "feature_row": feature_row,
        "variant_rows": variant_rows,
        "manifest_entry": manifest_entry,
    }


def _worker_process_item(task: dict) -> tuple[str, str, dict | None, str | None]:
    """Top-level multiprocessing worker for `build_k_sweep_dataset`."""
    try:
        res = process_single_sketch(
            image_path=task["image_path"],
            sketch_id=task["sketch_id"],
            category=task["category"],
            sketch_out_dir=task["sketch_dir"],
            k_values=task["k_list"],
            n_samples=task["n_samples"],
            save_npy=task["save_npy"],
            input_stroke_width=float(task["stroke_width"]),
            target_stroke_width=float(task["stroke_width"]),
        )
        return task["sketch_id"], task["category"], res, None
    except Exception as exc:
        return task["sketch_id"], task["category"], None, str(exc)


def build_k_sweep_dataset(
    output_dir: str | Path,
    categories: list[str] | None = None,
    per_category: int = 5,
    local_input_dir: str | Path | None = None,
    source: str = "quickdraw",
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    n_samples: int = 10000,
    cache_dir: str | Path | None = None,
    canvas_size: int = 512,
    stroke_width: int = 6,
    save_npy: bool = False,
    workers: int = 1,
    max_sketches: int | None = None,
) -> dict[str, Path]:
    """
    Builds a full Quick, Draw!, TU-Berlin, or local-raster pre-Fourier feature
    and multi-K reconstruction dataset ready for Gemini 1-100 judging and regression.
    Supports incremental checkpoint resume via `build_checkpoint.jsonl`.

    Returns:
        Dict mapping 'features_csv', 'k_variants_csv', and 'manifest_json' to paths.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    k_list = [int(k) for k in k_values]
    checkpoint_jsonl = out_root / "build_checkpoint.jsonl"

    work_items: list[dict] = []
    if local_input_dir is not None:
        work_items = load_local_sketches(local_input_dir)
    elif source.lower() == "tuberlin":
        tb_cache = cache_dir if cache_dir is not None else "data/tuberlin_cache"
        cats = categories if categories else DEFAULT_TUBERLIN_CATEGORIES
        print(f"Loading {per_category} complexity-stratified TU-Berlin sketches across {len(cats)} categories...")
        work_items = load_tuberlin_sketches(
            output_dir=out_root,
            categories=cats,
            per_category=per_category,
            cache_dir=tb_cache,
            canvas_size=canvas_size,
        )
    else:
        qd_cache = cache_dir if cache_dir is not None else "data/quickdraw_cache"
        cats = categories if categories else DEFAULT_CATEGORIES
        for cat in cats:
            print(f"Fetching {per_category} recognized Quick, Draw! sketches for '{cat}'...")
            records = fetch_quickdraw_category(
                category=cat,
                count=per_category,
                cache_dir=qd_cache,
                recognized_only=True,
            )
            slug = cat.strip().lower().replace(" ", "_")
            for idx, rec in enumerate(records):
                key_id = str(rec.get("key_id", idx))
                sketch_id = f"{slug}_{idx:03d}_{key_id[-6:]}"
                sketch_dir = out_root / slug / sketch_id
                orig_path = sketch_dir / "original.png"
                render_quickdraw_sketch(
                    rec["drawing"],
                    save_path=orig_path,
                    canvas_size=canvas_size,
                    stroke_width=stroke_width,
                )
                work_items.append({
                    "sketch_id": sketch_id,
                    "category": cat,
                    "source": "quickdraw",
                    "image_path": str(orig_path),
                    "sketch_dir": str(sketch_dir),
                })

    if max_sketches is not None:
        work_items = work_items[: int(max_sketches)]

    tasks = [
        {
            "sketch_id": item["sketch_id"],
            "category": item["category"],
            "image_path": item["image_path"],
            "sketch_dir": str(item.get("sketch_dir", out_root / item["category"] / item["sketch_id"])),
            "k_list": k_list,
            "n_samples": n_samples,
            "save_npy": save_npy,
            "stroke_width": stroke_width,
        }
        for item in work_items
    ]

    results_by_id: dict[str, dict] = {}
    failures: list[dict] = []

    if checkpoint_jsonl.exists():
        with open(checkpoint_jsonl, "r", encoding="utf-8") as ck_f:
            for line in ck_f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("ok"):
                    results_by_id[rec["sketch_id"]] = rec["res"]
                else:
                    failures.append(rec["failure"])
        print(f"Resuming dataset build from checkpoint: {len(results_by_id)} sketches already processed.", flush=True)

    pending_tasks = [t for t in tasks if t["sketch_id"] not in results_by_id]

    def _save_ck(ok: bool, sid: str, res_or_fail: dict) -> None:
        with open(checkpoint_jsonl, "a", encoding="utf-8") as ck_f:
            if ok:
                ck_f.write(json.dumps({"ok": True, "sketch_id": sid, "res": res_or_fail}) + "\n")
            else:
                ck_f.write(json.dumps({"ok": False, "sketch_id": sid, "failure": res_or_fail}) + "\n")

    if int(workers) > 1 and len(pending_tasks) > 1:
        print(f"\nProcessing {len(pending_tasks)} remaining sketches in parallel ({workers} workers)...", flush=True)
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            fut_map = {pool.submit(_worker_process_item, t): t for t in pending_tasks}
            done_count = len(results_by_id)
            for fut in as_completed(fut_map):
                done_count += 1
                sid, cat, res, err = fut.result()
                if err is not None:
                    print(f"[{done_count}/{len(tasks)}] [WARN] Skipped {sid}: {err}", flush=True)
                    fail = {"sketch_id": sid, "category": cat, "error": err}
                    failures.append(fail)
                    _save_ck(False, sid, fail)
                else:
                    results_by_id[sid] = res
                    _save_ck(True, sid, res)
                    if done_count % 10 == 0 or done_count == len(tasks):
                        print(f"[{done_count}/{len(tasks)}] Completed {sid} ({cat})", flush=True)
    else:
        for i, task in enumerate(pending_tasks, start=len(results_by_id) + 1):
            sid = task["sketch_id"]
            cat = task["category"]
            print(f"\n[{i}/{len(tasks)}] Processing {sid} ({cat})...", flush=True)
            _, _, res, err = _worker_process_item(task)
            if err is not None:
                print(f"  [WARN] Skipped {sid}: {err}", flush=True)
                fail = {"sketch_id": sid, "category": cat, "error": err}
                failures.append(fail)
                _save_ck(False, sid, fail)
            else:
                results_by_id[sid] = res
                _save_ck(True, sid, res)

    # Preserve deterministic input ordering
    feature_rows: list[dict] = []
    variant_rows: list[dict] = []
    manifest_entries: list[dict] = []
    for task in tasks:
        res = results_by_id.get(task["sketch_id"])
        if res is not None:
            feature_rows.append(res["feature_row"])
            variant_rows.extend(res["variant_rows"])
            manifest_entries.append(res["manifest_entry"])

    features_csv = out_root / "features.csv"
    k_variants_csv = out_root / "k_variants.csv"
    manifest_json = out_root / "manifest.json"

    pd.DataFrame(feature_rows).to_csv(features_csv, index=False)
    pd.DataFrame(variant_rows).to_csv(k_variants_csv, index=False)
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": source if local_input_dir is None else "local",
                "k_values": k_list,
                "n_samples": n_samples,
                "num_sketches": len(manifest_entries),
                "failures": failures,
                "sketches": manifest_entries,
            },
            f,
            indent=2,
        )

    print(f"\nDataset build complete: {len(manifest_entries)} sketches, {len(variant_rows)} K variants ({len(failures)} skipped).")
    print(f"  Features CSV  : {features_csv}")
    print(f"  K-Variants CSV: {k_variants_csv}")
    print(f"  Manifest JSON : {manifest_json}")
    return {
        "features_csv": features_csv,
        "k_variants_csv": k_variants_csv,
        "manifest_json": manifest_json,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a Quick, Draw! or TU-Berlin pre-Fourier feature & multi-K reconstruction dataset."
    )
    parser.add_argument(
        "--source",
        choices=["quickdraw", "tuberlin"],
        default="quickdraw",
        help="Sketch dataset source: 'quickdraw' (Google Quick, Draw!) or 'tuberlin' (TU-Berlin 250-class).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Category names (defaults to all 60 diverse categories for the chosen --source).",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=6,
        help="Complexity-stratified sketches to fetch per category (default: 6 -> 360 total).",
    )
    parser.add_argument(
        "--local-dir",
        type=str,
        default=None,
        help="Optional local folder of PNG/JPG sketches instead of Quick, Draw! / TU-Berlin.",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help="Fourier cutoff values K to reconstruct per sketch (default: 15 35 75 150 300).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10000,
        help="Uniform resampling point count N (default: 10000).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/quickdraw_dataset",
        help="Output directory for PNGs, CSVs, and manifest.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory for downloaded dataset files.",
    )
    parser.add_argument(
        "--max-sketches",
        type=int,
        default=None,
        help="Optional cap on number of sketches to process in this run (resumes from build_checkpoint.jsonl).",
    )
    parser.add_argument(
        "--save-npy",
        action="store_true",
        help="Also save `.npy` coordinate arrays for every K variant.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli().parse_args()
    build_k_sweep_dataset(
        output_dir=args.output_dir,
        categories=args.categories,
        per_category=args.per_category,
        local_input_dir=args.local_dir,
        source=args.source,
        k_values=args.k_values,
        n_samples=args.n_samples,
        cache_dir=args.cache_dir,
        save_npy=args.save_npy,
        workers=args.workers,
        max_sketches=args.max_sketches,
    )
