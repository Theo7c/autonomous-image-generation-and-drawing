"""
train_k_regressor.py

Trains and cross-validates regression models to select the optimal Fourier
frequency cutoff K from pre-Fourier sketch characteristics using the 1-100
Gemini quality scores as training labels.

Supports two complementary regression formulations:
  1. `--mode score` (recommended): Quality-score response-surface regressor
     predicting `y = ai_score (1..100)` from `(X_sketch_features, K, log(K))`
     using `GroupKFold` grouped by `sketch_id`. Uses ALL 5 scored options per
     sketch and selects `K* = argmax_K f(X_sketch, K)` at inference time.
  2. `--mode best_k`: Direct optimal-K regressor predicting `log(best_k)` (or
     `log(score_weighted_k)`) from `X_sketch_features` alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

METADATA_COLUMNS = {
    "sketch_id",
    "category",
    "original_image_path",
    "raw_euler_path",
    "contact_sheet_path",
}


def select_feature_columns(features_df: pd.DataFrame) -> list[str]:
    """Selects numeric pre-Fourier feature columns (excluding paths/IDs and target columns)."""
    cols: list[str] = []
    for col in features_df.columns:
        if col in METADATA_COLUMNS or col.startswith("smooth_pct_") or col.startswith("acc_pct_"):
            continue
        if pd.api.types.is_numeric_dtype(features_df[col]):
            cols.append(col)
    return cols


def build_synthetic_scores(k_variants_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates deterministic proxy 1-100 scores from accuracy and smoothness for
    end-to-end smoke testing before running `gemini_judge.py` with an API key.
    """
    df = k_variants_df.copy()
    acc = df["achieved_accuracy"].astype(float).to_numpy()
    smo = df["smoothness"].astype(float).to_numpy()
    # Rewards low Hausdorff error while penalizing excessive roughness/over-high K
    scores = np.clip(95.0 - 420.0 * acc - 160.0 * smo, 5.0, 99.0)
    df["ai_score"] = np.round(scores, 2)
    return df


def _build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=5.0)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=random_state)),
        ]),
        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=random_state)),
        ]),
    }


def _save_feature_importance_plot(
    model_pipe: Pipeline,
    feature_names: list[str],
    save_path: Path,
    title: str,
) -> None:
    """Plots top feature importances (or standardized Ridge coefficients)."""
    reg = model_pipe.named_steps["reg"]
    if hasattr(reg, "feature_importances_"):
        importances = np.asarray(reg.feature_importances_, dtype=float)
    elif hasattr(reg, "coef_"):
        importances = np.abs(np.asarray(reg.coef_, dtype=float)).ravel()
    else:
        return

    top_n = min(15, len(feature_names))
    order = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * top_n)), facecolor="white")
    ax.barh([feature_names[i] for i in order], importances[order], color="#2b6cb0")
    ax.set_xlabel("Importance / |Weight|")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=160, facecolor="white")
    plt.close(fig)


def predict_optimal_k(
    model_bundle: dict,
    sketch_features: dict[str, float],
    k_grid: np.ndarray | list[int] | None = None,
) -> tuple[int, float]:
    """
    Predicts optimal Fourier cutoff K for a new sketch given its pre-Fourier
    feature dictionary and a saved `model_bundle` from `train_and_evaluate()`.

    Returns:
        Tuple of `(predicted_k, predicted_score_or_nan)`.
    """
    model = model_bundle["model"]
    mode = model_bundle["mode"]
    feat_cols = model_bundle["feature_columns"]

    if mode == "score":
        grid = np.asarray(
            k_grid if k_grid is not None else np.arange(10, 405, 5),
            dtype=float,
        )
        rows = []
        for k_val in grid:
            row = {c: sketch_features.get(c, np.nan) for c in feat_cols if c not in ("k", "log_k")}
            row["k"] = float(k_val)
            row["log_k"] = float(np.log(max(k_val, 1.0)))
            rows.append(row)
        x_df = pd.DataFrame(rows)[feat_cols]
        preds = model.predict(x_df)
        best_idx = int(np.argmax(preds))
        return int(round(grid[best_idx])), float(preds[best_idx])

    x_df = pd.DataFrame([{c: sketch_features.get(c, np.nan) for c in feat_cols}])[feat_cols]
    log_k_pred = float(model.predict(x_df)[0])
    k_pred = int(np.clip(round(float(np.exp(log_k_pred))), 5, 1000))
    return k_pred, float("nan")


def train_and_evaluate(
    features_csv: str | Path,
    output_dir: str | Path,
    ai_scores_csv: str | Path | None = None,
    ai_best_k_csv: str | Path | None = None,
    k_variants_csv: str | Path | None = None,
    mode: str = "score",
    best_k_target: str = "best_k",
    synthetic_scores: bool = False,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Trains & cross-validates Ridge, RandomForest, and GradientBoosting models
    on pre-Fourier features + Gemini 1-100 scores, saving the winning model
    bundle, CV report JSON, and feature importance plot.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_csv(features_csv)
    base_feat_cols = select_feature_columns(features_df)
    if not base_feat_cols:
        raise ValueError("No numeric pre-Fourier feature columns found in features.csv.")

    models = _build_candidate_models(random_state=random_state)
    cv_results: dict[str, dict] = {}

    if mode == "score":
        if synthetic_scores:
            if k_variants_csv is None:
                raise ValueError("--k-variants is required when using --synthetic-scores.")
            scores_df = build_synthetic_scores(pd.read_csv(k_variants_csv))
        else:
            if ai_scores_csv is None:
                raise ValueError("--ai-scores is required for --mode score (or pass --synthetic-scores).")
            scores_df = pd.read_csv(ai_scores_csv)

        merged = scores_df.merge(features_df, on=["sketch_id"], suffixes=("", "_feat"))
        merged["log_k"] = np.log(np.maximum(merged["k"].astype(float), 1.0))
        feat_cols = base_feat_cols + ["k", "log_k"]

        X = merged[feat_cols]
        y = merged["ai_score"].astype(float).to_numpy()
        groups = merged["sketch_id"].astype(str).to_numpy()
        n_unique_groups = len(np.unique(groups))

        if n_unique_groups >= 2:
            splits = min(n_splits, n_unique_groups)
            splitter = GroupKFold(n_splits=splits)
            fold_indices = list(splitter.split(X, y, groups=groups))
        else:
            fold_indices = []

        for name, pipe in models.items():
            if fold_indices:
                oof_preds = np.zeros_like(y, dtype=float)
                for train_idx, val_idx in fold_indices:
                    pipe.fit(X.iloc[train_idx], y[train_idx])
                    oof_preds[val_idx] = pipe.predict(X.iloc[val_idx])
                mae = float(mean_absolute_error(y, oof_preds))
                rmse = float(root_mean_squared_error(y, oof_preds))
                r2 = float(r2_score(y, oof_preds)) if len(y) > 1 else float("nan")
            else:
                pipe.fit(X, y)
                preds = pipe.predict(X)
                mae = float(mean_absolute_error(y, preds))
                rmse = float(root_mean_squared_error(y, preds))
                r2 = float("nan")
            cv_results[name] = {"cv_mae_score": mae, "cv_rmse_score": rmse, "cv_r2_score": r2}

        best_model_name = min(cv_results, key=lambda k: cv_results[k]["cv_rmse_score"])
        best_model = models[best_model_name]
        best_model.fit(X, y)

    elif mode == "best_k":
        if synthetic_scores:
            if k_variants_csv is None:
                raise ValueError("--k-variants is required when using --synthetic-scores.")
            scores_df = build_synthetic_scores(pd.read_csv(k_variants_csv))
            idx_best = scores_df.groupby("sketch_id")["ai_score"].idxmax()
            labels_df = scores_df.loc[idx_best, ["sketch_id", "k"]].rename(columns={"k": "best_k"})
            target_col = "best_k"
        else:
            if ai_best_k_csv is None:
                raise ValueError("--ai-best-k is required for --mode best_k.")
            labels_df = pd.read_csv(ai_best_k_csv)
            target_col = best_k_target

        merged = labels_df.merge(features_df, on=["sketch_id"], suffixes=("", "_feat"))
        feat_cols = base_feat_cols
        X = merged[feat_cols]
        y_k = np.maximum(merged[target_col].astype(float).to_numpy(), 1.0)
        y_log = np.log(y_k)

        if len(merged) >= 2:
            splits = min(n_splits, len(merged))
            splitter = KFold(n_splits=splits, shuffle=True, random_state=random_state)
            fold_indices = list(splitter.split(X, y_log))
        else:
            fold_indices = []

        for name, pipe in models.items():
            if fold_indices:
                oof_log = np.zeros_like(y_log, dtype=float)
                for train_idx, val_idx in fold_indices:
                    pipe.fit(X.iloc[train_idx], y_log[train_idx])
                    oof_log[val_idx] = pipe.predict(X.iloc[val_idx])
                oof_k = np.exp(oof_log)
                mae_k = float(mean_absolute_error(y_k, oof_k))
                rmse_log = float(root_mean_squared_error(y_log, oof_log))
                r2_log = float(r2_score(y_log, oof_log)) if len(y_log) > 1 else float("nan")
            else:
                pipe.fit(X, y_log)
                pred_log = pipe.predict(X)
                mae_k = float(mean_absolute_error(y_k, np.exp(pred_log)))
                rmse_log = float(root_mean_squared_error(y_log, pred_log))
                r2_log = float("nan")
            cv_results[name] = {
                "cv_mae_k": mae_k,
                "cv_rmse_log_k": rmse_log,
                "cv_r2_log_k": r2_log,
            }

        best_model_name = min(cv_results, key=lambda k: cv_results[k]["cv_rmse_log_k"])
        best_model = models[best_model_name]
        best_model.fit(X, y_log)
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'score' or 'best_k'.")

    bundle = {
        "mode": mode,
        "best_model_name": best_model_name,
        "feature_columns": feat_cols,
        "model": best_model,
        "cv_results": cv_results,
    }
    model_path = out_root / f"k_selector_{mode}_{best_model_name}.joblib"
    joblib.dump(bundle, model_path)

    metrics_path = out_root / "cv_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": mode,
                "best_model": best_model_name,
                "num_rows": int(len(X)),
                "num_features": int(len(feat_cols)),
                "synthetic_scores": bool(synthetic_scores),
                "cv_results": cv_results,
            },
            f,
            indent=2,
        )

    imp_plot = out_root / "feature_importance.png"
    _save_feature_importance_plot(
        best_model,
        feat_cols,
        imp_plot,
        title=f"Top Features — {best_model_name} (mode={mode})",
    )

    print(f"Trained K-selection regressor (mode={mode}, winner={best_model_name}).")
    print(f"  Model bundle : {model_path}")
    print(f"  CV metrics   : {metrics_path}")
    return {
        "bundle": bundle,
        "model_path": model_path,
        "metrics_path": metrics_path,
        "importance_plot": imp_plot,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train regression models predicting optimal Fourier K from pre-Fourier features & Gemini 1-100 scores."
    )
    parser.add_argument("--features", required=True, help="Path to features.csv from dataset_builder.")
    parser.add_argument("--ai-scores", default=None, help="Path to ai_scores.csv from gemini_judge.")
    parser.add_argument("--ai-best-k", default=None, help="Path to ai_best_k.csv from gemini_judge.")
    parser.add_argument("--k-variants", default=None, help="Path to k_variants.csv (needed for --synthetic-scores).")
    parser.add_argument(
        "--mode",
        choices=["score", "best_k"],
        default="score",
        help="Training mode: 'score' predicts 1-100 quality f(X, K); 'best_k' predicts log(best_k).",
    )
    parser.add_argument(
        "--best-k-target",
        choices=["best_k", "score_weighted_k", "top_scored_k"],
        default="best_k",
        help="Target column when --mode best_k is selected.",
    )
    parser.add_argument(
        "--synthetic-scores",
        action="store_true",
        help="Use deterministic accuracy/smoothness proxy scores (1-100) for smoke testing.",
    )
    parser.add_argument("--output-dir", default="outputs/k_regressor", help="Output directory.")
    return parser


if __name__ == "__main__":
    args = _build_cli().parse_args()
    train_and_evaluate(
        features_csv=args.features,
        output_dir=args.output_dir,
        ai_scores_csv=args.ai_scores,
        ai_best_k_csv=args.ai_best_k,
        k_variants_csv=args.k_variants,
        mode=args.mode,
        best_k_target=args.best_k_target,
        synthetic_scores=args.synthetic_scores,
    )
