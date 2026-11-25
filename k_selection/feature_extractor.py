"""
feature_extractor.py

Extracts comprehensive, scale-invariant image, topological graph, bridging,
Eulerian routing, and pre-truncation DFT spectral characteristics BEFORE
choosing a Fourier frequency cutoff K.

These features serve as the X matrix for training regression models that
predict optimal K (or expected visual quality score at a given K).
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from path_generation.graph_formulation import compute_polyline_length


def _compute_spectral_features(coeffs: np.ndarray) -> dict[str, float]:
    """
    Computes pre-truncation spectral energy distribution descriptors from the
    full complex DFT coefficients `coeffs` (excluding DC component k = 0).
    """
    n = len(coeffs)
    half = (n - 1) // 2
    if half < 1:
        return {
            "spectral_k90": 1.0,
            "spectral_k95": 1.0,
            "spectral_k99": 1.0,
            "high_freq_energy_ratio_50": 0.0,
            "high_freq_energy_ratio_150": 0.0,
            "spectral_centroid": 1.0,
            "spectral_entropy": 0.0,
        }

    # Combine symmetric +k and -k circular harmonic energies for k = 1..half
    pos_power = np.abs(coeffs[1 : half + 1]) ** 2
    neg_power = np.abs(coeffs[n - 1 : n - 1 - half : -1]) ** 2
    band_power = pos_power + neg_power
    total_ac_power = float(np.sum(band_power))

    if total_ac_power <= 1e-18:
        return {
            "spectral_k90": 1.0,
            "spectral_k95": 1.0,
            "spectral_k99": 1.0,
            "high_freq_energy_ratio_50": 0.0,
            "high_freq_energy_ratio_150": 0.0,
            "spectral_centroid": 1.0,
            "spectral_entropy": 0.0,
        }

    p = band_power / total_ac_power
    cum_p = np.cumsum(p)
    ks = np.arange(1, half + 1, dtype=float)

    def _k_for_energy(threshold: float) -> float:
        idx = int(np.searchsorted(cum_p, threshold))
        return float(min(idx + 1, half))

    hf_50 = float(np.sum(p[50:])) if half > 50 else 0.0
    hf_150 = float(np.sum(p[150:])) if half > 150 else 0.0
    centroid = float(np.sum(ks * p))
    p_safe = p[p > 1e-15]
    entropy = float(-np.sum(p_safe * np.log(p_safe)) / np.log(len(p)))

    return {
        "spectral_k90": _k_for_energy(0.90),
        "spectral_k95": _k_for_energy(0.95),
        "spectral_k99": _k_for_energy(0.99),
        "high_freq_energy_ratio_50": hf_50,
        "high_freq_energy_ratio_150": hf_150,
        "spectral_centroid": centroid,
        "spectral_entropy": entropy,
    }


def extract_pre_fourier_features(
    binary_mask: np.ndarray,
    skeleton: np.ndarray,
    canvas_diag: float,
    base_graph: nx.MultiGraph,
    bridged_graph: nx.MultiGraph,
    euler_graph: nx.MultiGraph,
    route: list[tuple[int, int, int]],
    raw_polyline: np.ndarray,
    route_descriptors: dict[str, float],
    fourier_coeffs: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Computes all scale-invariant raster, graph-topological, bridging, Eulerian
    routing, and pre-truncation spectral features prior to selecting cutoff K.

    Args:
        binary_mask: Cropped/padded foreground mask from Step 1.
        skeleton: Single-pixel Lee skeleton from Step 1.
        canvas_diag: Active bounding-box diagonal D.
        base_graph: Refined base multigraph G = (V, E) from Step 1.
        bridged_graph: Subdivided & Double-MST bridged graph from Step 2.
        euler_graph: CPP-Eulerised multigraph from Step 3.
        route: Ordered Eulerian circuit edge list from Step 3.
        raw_polyline: Continuous stitched 2D polyline from Step 3.
        route_descriptors: Descriptor dict from `compute_route_descriptors()`.
        fourier_coeffs: Optional full forward DFT array (pre-truncation).

    Returns:
        Flat dictionary of float feature values ready for DataFrame / ML ingestion.
    """
    safe_diag = max(float(canvas_diag), 1e-6)

    # 1. Raster / skeleton features
    h_px, w_px = binary_mask.shape
    mask_area = float(max(1, h_px * w_px))
    ink_pixels = float(np.sum(binary_mask > 0))
    skel_pixels = float(np.sum(skeleton > 0))
    aspect_ratio = float(w_px / max(1, h_px))

    # 2. Base graph topological features (Step 1)
    num_components = nx.number_connected_components(base_graph) if base_graph.number_of_nodes() > 0 else 0
    base_nodes = base_graph.number_of_nodes()
    base_edges = base_graph.number_of_edges()
    degrees = [d for _, d in base_graph.degree()]
    num_endpoints = sum(1 for d in degrees if d == 1)
    num_junctions = sum(1 for d in degrees if d >= 3)
    num_odd_nodes = sum(1 for d in degrees if d % 2 == 1)
    cyclomatic_number = max(0, base_edges - base_nodes + num_components)
    mean_degree = float(np.mean(degrees)) if degrees else 0.0
    max_degree = float(max(degrees)) if degrees else 0.0

    base_edge_lens = [
        compute_polyline_length(data["pts"]) / safe_diag
        for _, _, _, data in base_graph.edges(keys=True, data=True)
    ]
    mean_edge_len_norm = float(np.mean(base_edge_lens)) if base_edge_lens else 0.0
    std_edge_len_norm = float(np.std(base_edge_lens)) if base_edge_lens else 0.0
    total_base_stroke_norm = float(np.sum(base_edge_lens)) if base_edge_lens else 0.0

    # 3. Subdivision & Double-MST bridging features (Step 2)
    num_sharp_corners = sum(
        1 for _, attrs in bridged_graph.nodes(data=True) if attrs.get("kind") == "corner"
    )
    num_subdiv_nodes = sum(
        1 for _, attrs in bridged_graph.nodes(data=True) if attrs.get("kind") == "subdivision"
    )
    num_bridges = sum(
        1 for _, _, _, data in bridged_graph.edges(keys=True, data=True) if data.get("bridge", False)
    )
    sharp_corner_density = float(num_sharp_corners / max(total_base_stroke_norm, 1e-6))

    # 4. Eulerian route features (Step 3)
    num_duplicated_edges = sum(
        1 for _, _, _, data in euler_graph.edges(keys=True, data=True) if data.get("duplicated", False)
    )
    doubled_prop = float(route_descriptors.get("doubled_path_prop", 0.0))
    bridge_prop = float(route_descriptors.get("mst_bridge_len_prop", 0.0))
    total_overhead_prop = doubled_prop + bridge_prop

    features: dict[str, float] = {
        # Raster / image
        "canvas_width": float(w_px),
        "canvas_height": float(h_px),
        "canvas_diag": float(canvas_diag),
        "aspect_ratio": aspect_ratio,
        "ink_density": ink_pixels / mask_area,
        "skeleton_pixel_ratio": skel_pixels / mask_area,
        "skeleton_to_ink_ratio": skel_pixels / max(ink_pixels, 1.0),
        # Base graph (Step 1)
        "num_components": float(num_components),
        "base_num_nodes": float(base_nodes),
        "base_num_edges": float(base_edges),
        "num_endpoints": float(num_endpoints),
        "num_junctions": float(num_junctions),
        "num_odd_nodes": float(num_odd_nodes),
        "cyclomatic_number": float(cyclomatic_number),
        "mean_node_degree": mean_degree,
        "max_node_degree": max_degree,
        "mean_edge_len_norm": mean_edge_len_norm,
        "std_edge_len_norm": std_edge_len_norm,
        "total_base_stroke_norm": total_base_stroke_norm,
        # Subdivision & bridging (Step 2)
        "subdivided_num_nodes": float(bridged_graph.number_of_nodes()),
        "num_subdivision_nodes": float(num_subdiv_nodes),
        "num_sharp_corners": float(num_sharp_corners),
        "sharp_corner_density": sharp_corner_density,
        "num_bridges": float(num_bridges),
        # Eulerian route (Step 3)
        "num_duplicated_edges": float(num_duplicated_edges),
        "num_route_steps": float(len(route)),
        "raw_polyline_vertices": float(len(raw_polyline)),
        "tortuosity_len_to_diag": float(route_descriptors.get("tortuosity_len_to_diag", 0.0)),
        "doubled_path_prop": doubled_prop,
        "mst_bridge_len_prop": bridge_prop,
        "total_overhead_prop": total_overhead_prop,
        "total_turn_angle_deg": float(route_descriptors.get("total_turn_angle_deg", 0.0)),
        "mean_junction_turn_deg": float(route_descriptors.get("mean_junction_turn_deg", 0.0)),
        "rms_vertex_turn_deg": float(route_descriptors.get("rms_vertex_turn_deg", 0.0)),
        "acute_turn_fraction": float(route_descriptors.get("acute_turn_fraction", 0.0)),
    }

    # 5. Pre-truncation DFT spectral distribution features
    if fourier_coeffs is not None:
        features.update(_compute_spectral_features(fourier_coeffs))

    return features
