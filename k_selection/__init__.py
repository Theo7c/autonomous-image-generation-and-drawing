"""
k_selection
-----------
Google Quick, Draw! sketch ingestion, pre-Fourier topological/spectral feature
extraction, 5-variant Fourier K-sweep dataset building, Gemini free-tier VLM
1-100 scoring, and regression training for automatic Fourier cutoff K selection.
"""

from importlib import import_module

_EXPORTS = {
    "DEFAULT_CATEGORIES": (".quickdraw_loader", "DEFAULT_CATEGORIES"),
    "fetch_quickdraw_category": (".quickdraw_loader", "fetch_quickdraw_category"),
    "load_local_sketches": (".quickdraw_loader", "load_local_sketches"),
    "render_quickdraw_sketch": (".quickdraw_loader", "render_quickdraw_sketch"),
    "extract_pre_fourier_features": (".feature_extractor", "extract_pre_fourier_features"),
    "DEFAULT_K_VALUES": (".dataset_builder", "DEFAULT_K_VALUES"),
    "process_single_sketch": (".dataset_builder", "process_single_sketch"),
    "build_k_sweep_dataset": (".dataset_builder", "build_k_sweep_dataset"),
    "build_judge_request_payload": (".gemini_judge", "build_judge_request_payload"),
    "judge_dataset_with_gemini": (".gemini_judge", "judge_dataset_with_gemini"),
    "train_and_evaluate": (".train_k_regressor", "train_and_evaluate"),
    "predict_optimal_k": (".train_k_regressor", "predict_optimal_k"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
