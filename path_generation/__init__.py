"""
path_generation
---------------
Core 5-step continuous one-line drawing generation and evaluation package:
  1. Pre-processing & medial-axis graph extraction (`graph_formulation`)
  2. Sharp-corner / long-edge subdivision & Double MST bridging (`double_mst`)
  3. Chinese Postman Eulerisation & minimum-angle Fleury tour (`route_mapping`)
  4. Uniform resampling & DFT frequency-truncation smoothing (`fourier_reconstruction`)
  5. Normalised Hausdorff accuracy & discrete smoothness metrics (`metrics`)
"""

from .double_mst import double_mst_bridging, plot_bridged_graph
from .fourier_reconstruction import (
    filter_coeffs,
    find_k_percentiles,
    find_lowest_k_for_accuracy,
    forward_fourier,
    inverse_fourier_descriptors,
    reconstruct_for_accuracy_thresholds,
    reconstruct_for_k_values,
    resample_polyline_uniform,
    save_polyline_svg,
)
from .full_pipeline import run_oneline_pipeline
from .graph_formulation import build_graph_from_image
from .metrics import calc_metric, compute_weighted_loss
from .route_mapping import (
    chinese_postman,
    compute_route_descriptors,
    compute_total_turn_angle,
)

__all__ = [
    "build_graph_from_image",
    "double_mst_bridging",
    "plot_bridged_graph",
    "chinese_postman",
    "compute_route_descriptors",
    "compute_total_turn_angle",
    "resample_polyline_uniform",
    "forward_fourier",
    "filter_coeffs",
    "inverse_fourier_descriptors",
    "find_lowest_k_for_accuracy",
    "reconstruct_for_accuracy_thresholds",
    "reconstruct_for_k_values",
    "find_k_percentiles",
    "save_polyline_svg",
    "calc_metric",
    "compute_weighted_loss",
    "run_oneline_pipeline",
]
