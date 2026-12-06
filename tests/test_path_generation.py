"""End-to-end tests for the core 5-step one-line path_generation package."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import networkx as nx
import numpy as np
from PIL import Image, ImageDraw

from path_generation import (
    calc_metric,
    find_k_percentiles,
    forward_fourier,
    reconstruct_for_k_values,
    resample_polyline_uniform,
    run_oneline_pipeline,
)
from path_generation.graph_formulation import build_graph_from_image, load_and_scale_image


def _create_synthetic_multi_component_sketch(save_path: Path) -> Path:
    """Creates a clean 2-component raster sketch (circle + disconnected triangle)."""
    img = Image.new("L", (400, 400), color=255)
    draw = ImageDraw.Draw(img)
    # Component 1: circle
    draw.ellipse((45, 70, 175, 200), outline=0, width=8)
    # Component 2: disconnected triangle
    draw.polygon([(240, 290), (350, 290), (295, 130)], outline=0, width=8)
    img.save(save_path)
    return save_path


def test_full_oneline_pipeline_end_to_end(tmp_path: Path) -> None:
    sketch = _create_synthetic_multi_component_sketch(tmp_path / "two_shapes.png")
    out_dir = tmp_path / "pipeline_out"

    results = run_oneline_pipeline(
        image_path=sketch,
        output_path=out_dir,
        accuracy_thresholds=[0.04, 0.015],
        n_samples=2000,
        save_all_intermediaries=False,
    )

    assert nx.number_connected_components(results["base_graph"]) == 2
    assert nx.is_connected(results["bridged_graph"])
    assert nx.is_eulerian(results["euler_graph"])
    assert len(results["route"]) == results["euler_graph"].number_of_edges()
    assert "tortuosity_len_to_diag" in results["route_descriptors"]
    assert results["route_descriptors"]["mst_bridge_len_prop"] > 0.0

    # Higher accuracy threshold (looser) should require <= K than tighter threshold
    ks = results["best_k_list"]
    assert len(ks) == 2
    assert ks[0] <= ks[1]
    assert len(results["saved_files"]["final_images"]) == 2
    for img_p in results["saved_files"]["final_images"]:
        assert Path(img_p).exists()


def test_reconstruct_for_k_values_and_percentiles() -> None:
    # Closed square trajectory
    t = np.linspace(0, 1, 200, endpoint=False)
    square = np.vstack([
        np.column_stack((t, np.zeros_like(t))),
        np.column_stack((np.ones_like(t), t)),
        np.column_stack((1.0 - t, np.ones_like(t))),
        np.column_stack((np.zeros_like(t), 1.0 - t)),
    ])
    z = resample_polyline_uniform(square, n_samples=2000)
    coeffs, _ = forward_fourier(z)

    k_res = reconstruct_for_k_values(coeffs, z, [5, 25, 100])
    assert [r["k"] for r in k_res] == [5, 25, 100]
    # Accuracy error should decrease (improve) substantially from K=5 to K=100
    assert k_res[2]["achieved_accuracy"] < k_res[0]["achieved_accuracy"]
    for r in k_res:
        assert 0.0 <= r["achieved_accuracy"] <= 1.0
        assert 0.0 <= r["smoothness"] <= 1.0

    pct = find_k_percentiles(coeffs, z, n_points=5, max_k=150)
    assert len(pct["smoothness_percentile_ks"]) == 5
    assert len(pct["accuracy_percentile_ks"]) == 5

    # Direct metric check
    acc, idx = calc_metric(k_res[1]["reconstructed_z"], z, mtype="Accuracy")
    assert 0.0 <= acc <= 1.0
    assert len(idx) == 3


def test_canny_edge_extraction(tmp_path: Path) -> None:
    if importlib.util.find_spec("cv2") is None:
        return

    # Synthetic RGB photo-like image: filled shapes on a light gray background
    img = Image.new("RGB", (320, 320), color=(230, 230, 230))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 150, 160), fill=(60, 80, 120))
    draw.ellipse((170, 130, 280, 250), fill=(180, 50, 50))
    img_path = tmp_path / "canny_shapes.png"
    img.save(img_path)

    binary_mask, scale_factor, canvas_diag = load_and_scale_image(
        str(img_path),
        use_canny=True,
    )
    assert binary_mask.dtype == bool
    assert np.any(binary_mask)
    assert scale_factor == 1.0
    assert canvas_diag > 0.0

    graph, skeleton, diag, _ = build_graph_from_image(
        str(img_path),
        use_canny=True,
    )
    assert np.any(skeleton > 0)
    assert diag > 0.0
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0
