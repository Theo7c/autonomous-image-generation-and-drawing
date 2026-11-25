"""Tests for Quick, Draw! rasterization, pre-Fourier features, Gemini judge, and K-regressor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from k_selection.dataset_builder import build_k_sweep_dataset, process_single_sketch
from k_selection.gemini_judge import (
    build_judge_request_payload,
    judge_dataset_with_gemini,
    parse_judge_response,
    shuffle_candidates_for_sketch,
)
from k_selection.quickdraw_loader import render_quickdraw_sketch
from k_selection.train_k_regressor import predict_optimal_k, train_and_evaluate


def _synthetic_quickdraw_house() -> list[list[list[float]]]:
    """Synthetic Quick, Draw! format house (box + triangular roof + door)."""
    return [
        [[40, 210, 210, 40, 40], [110, 110, 230, 230, 110]],
        [[30, 125, 220], [110, 30, 110]],
        [[105, 105, 145, 145], [230, 165, 165, 230]],
    ]


def _synthetic_quickdraw_sun() -> list[list[list[float]]]:
    """Synthetic Quick, Draw! format sun (circle + 4 rays)."""
    theta = np.linspace(0, 2 * np.pi, 40)
    cx, cy, r = 128.0, 128.0, 45.0
    strokes = [[(cx + r * np.cos(theta)).tolist(), (cy + r * np.sin(theta)).tolist()]]
    for ang in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
        strokes.append([
            [cx + 60 * np.cos(ang), cx + 95 * np.cos(ang)],
            [cy + 60 * np.sin(ang), cy + 95 * np.sin(ang)],
        ])
    return strokes


def test_quickdraw_render_features_judge_and_regression(tmp_path: Path) -> None:
    local_dir = tmp_path / "sketches"
    local_dir.mkdir()

    # Render 3 distinct synthetic Quick, Draw! sketches into local_dir
    render_quickdraw_sketch(_synthetic_quickdraw_house(), save_path=local_dir / "house_01.png")
    render_quickdraw_sketch(_synthetic_quickdraw_sun(), save_path=local_dir / "sun_01.png")
    # Third variant: slightly stretched house
    house_wide = [[[x * 1.15, y] for x, y in zip(s[0], s[1])] for s in _synthetic_quickdraw_house()]
    house_wide_qd = [[[p[0] for p in stroke], [p[1] for p in stroke]] for stroke in house_wide]
    render_quickdraw_sketch(house_wide_qd, save_path=local_dir / "house_02.png")

    dataset_dir = tmp_path / "dataset"
    paths = build_k_sweep_dataset(
        output_dir=dataset_dir,
        local_input_dir=local_dir,
        k_values=[10, 25, 50, 100, 200],
        n_samples=2000,
    )

    features_df = pd.read_csv(paths["features_csv"])
    variants_df = pd.read_csv(paths["k_variants_csv"])
    assert len(features_df) == 3
    assert len(variants_df) == 15  # 3 sketches x 5 K values

    # Verify key pre-Fourier features exist and are finite
    for col in [
        "num_components",
        "num_sharp_corners",
        "sharp_corner_density",
        "tortuosity_len_to_diag",
        "doubled_path_prop",
        "mst_bridge_len_prop",
        "spectral_k95",
        "spectral_entropy",
    ]:
        assert col in features_df.columns
        assert np.all(np.isfinite(features_df[col].to_numpy()))

    # Verify Gemini judge payload assembly, A-E randomization, parsing, and dry-run
    with open(paths["manifest_json"], "r", encoding="utf-8") as f:
        manifest = json.load(f)
    first = manifest["sketches"][0]
    slots = shuffle_candidates_for_sketch(first["sketch_id"], first["candidates"])
    assert [s[0] for s in slots] == ["A", "B", "C", "D", "E"]
    payload = build_judge_request_payload(first["original_image_path"], slots, category="house")
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    # Original image + 5 candidates = 6 inline_data parts
    inline_parts = [p for p in payload["contents"][0]["parts"] if "inline_data" in p]
    assert len(inline_parts) == 6

    mock_json = json.dumps({
        "scores": {"A": 42, "B": 88, "C": 71, "D": 65, "E": 50},
        "best_option": "B",
        "rationale": "Option B preserves structure cleanly with smooth lines.",
    })
    score_rows, summary_row = parse_judge_response(
        mock_json, first["sketch_id"], "house", slots, "gemini-2.5-flash"
    )
    assert len(score_rows) == 5
    b_k = dict(slots)["B"]["k"]
    assert summary_row["best_k"] == b_k
    assert summary_row["best_score"] == 88.0

    judge_out = judge_dataset_with_gemini(
        manifest_path=paths["manifest_json"],
        output_dir=tmp_path / "judge_dry",
        dry_run=True,
    )
    ai_scores_df = pd.read_csv(judge_out["ai_scores_csv"])
    ai_best_df = pd.read_csv(judge_out["ai_best_k_csv"])
    assert len(ai_scores_df) == 15
    assert len(ai_best_df) == 3

    # Train Mode A (1-100 quality-score regressor with GroupKFold) using Gemini dry-run scores
    res_score = train_and_evaluate(
        features_csv=paths["features_csv"],
        ai_scores_csv=judge_out["ai_scores_csv"],
        output_dir=tmp_path / "model_score",
        mode="score",
        n_splits=3,
    )
    assert res_score["model_path"].exists()
    assert res_score["importance_plot"].exists()

    sample_feats = features_df.iloc[0].to_dict()
    pred_k, pred_score = predict_optimal_k(res_score["bundle"], sample_feats)
    assert 10 <= pred_k <= 400
    assert np.isfinite(pred_score)

    # Train Mode B (direct best_k regressor)
    res_best = train_and_evaluate(
        features_csv=paths["features_csv"],
        ai_best_k_csv=judge_out["ai_best_k_csv"],
        output_dir=tmp_path / "model_best_k",
        mode="best_k",
        n_splits=3,
    )
    pred_k_direct, _ = predict_optimal_k(res_best["bundle"], sample_feats)
    assert 5 <= pred_k_direct <= 1000
