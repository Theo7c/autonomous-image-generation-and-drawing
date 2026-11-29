"""
benchmark_datasets.py

Rigorous Train / Validation / Held-Out Test cross-domain benchmark comparing
automated Fourier cutoff (K) regression models trained on:
  1. Google Quick, Draw! only
  2. TU-Berlin Sketch Dataset only
  3. Combined (Quick, Draw! + TU-Berlin)

Key methodological guarantees:
  - Strict grouped & stratified 60% Train / 20% Validation / 20% Held-Out Test
    splits per domain (grouped by `sketch_id` so all 5 K-variants of a sketch
    stay strictly in one split; stratified by Gemini `best_k`).
  - Model family & hyperparameter selection performed EXCLUSIVELY on the
    Validation split (zero test-set peeking).
  - Full 3x3 cross-domain generalization matrix evaluated on untouched Held-Out
    Test splits (`Quick, Draw! Test`, `TU-Berlin Test`, `Combined Test`),
    reporting R^2, MAE, RMSE, mean achieved Gemini score vs. fixed-K baselines
    and oracle, exact K match %, and within +-1 K-bin %.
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
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .train_k_regressor import select_feature_columns


def _load_domain_frames(
    features_csv: str | Path,
    ai_scores_csv: str | Path,
    ai_best_k_csv: str | Path,
    domain: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Loads features + Gemini score rows for a single domain and tags `domain`."""
    feats = pd.read_csv(features_csv)
    scores = pd.read_csv(ai_scores_csv)
    best_k = pd.read_csv(ai_best_k_csv)

    feat_cols = select_feature_columns(feats)
    merged = scores.merge(feats[["sketch_id"] + feat_cols], on="sketch_id", how="inner")
    merged["domain"] = domain
    merged["k_val"] = merged["k"].astype(float)
    merged["log_k"] = np.log(merged["k_val"])

    best_meta = best_k[["sketch_id", "best_k", "score_weighted_k"]].drop_duplicates("sketch_id").copy()
    best_meta["domain"] = domain
    best_meta = best_meta.merge(feats[["sketch_id"] + feat_cols], on="sketch_id", how="inner")
    return merged, best_meta, feat_cols


def stratified_group_three_way_split(
    sketch_meta: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    random_state: int = 42,
) -> dict[str, set[str]]:
    """
    Splits unique sketches into disjoint Train / Val / Test sets stratified by
    `best_k` (collapsing rare strata with <3 samples into adjacent K bins if needed).
    """
    ids = sketch_meta["sketch_id"].to_numpy()
    strat = sketch_meta["best_k"].astype(int).to_numpy().copy()

    # Ensure every stratum has enough members for two stratified splits
    vc = pd.Series(strat).value_counts()
    for rare_k, cnt in vc.items():
        if cnt < 5:
            # Merge into nearest populated K value
            candidates = [k for k, c in vc.items() if c >= 5]
            if candidates:
                nearest = min(candidates, key=lambda k: abs(np.log(k) - np.log(rare_k)))
                strat[strat == rare_k] = nearest

    test_frac = 1.0 - train_frac - val_frac
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=random_state)
    trainval_idx, test_idx = next(sss1.split(ids, strat))

    rel_val_frac = val_frac / (train_frac + val_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_val_frac, random_state=random_state + 1)
    tr_sub, va_sub = next(sss2.split(ids[trainval_idx], strat[trainval_idx]))

    train_ids = set(ids[trainval_idx[tr_sub]])
    val_ids = set(ids[trainval_idx[va_sub]])
    test_ids = set(ids[test_idx])

    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def _candidate_score_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Candidate regression pipelines evaluated strictly on the Validation split."""
    return {
        "ridge_a10": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "ridge_a50": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=50.0)),
        ]),
        "rf_leaf2": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=350, min_samples_leaf=2, random_state=random_state, n_jobs=-1
            )),
        ]),
        "rf_leaf4": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=350, min_samples_leaf=4, random_state=random_state, n_jobs=-1
            )),
        ]),
        "extratrees_leaf2": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(
                n_estimators=350, min_samples_leaf=2, random_state=random_state, n_jobs=-1
            )),
        ]),
        "gbr_d3": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(
                n_estimators=220, max_depth=3, learning_rate=0.04, subsample=0.85, random_state=random_state
            )),
        ]),
        "gbr_d4": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(
                n_estimators=220, max_depth=4, learning_rate=0.04, subsample=0.85, random_state=random_state
            )),
        ]),
    }


def evaluate_score_predictions(
    eval_df: pd.DataFrame,
    y_pred: np.ndarray,
    k_order: list[int] | None = None,
) -> dict:
    """Computes regression + per-sketch argmax_K selection quality metrics."""
    y_true = eval_df["ai_score"].to_numpy(dtype=float)
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))

    tmp = eval_df[["sketch_id", "k", "ai_score"]].copy()
    tmp["pred"] = y_pred
    ks = k_order if k_order is not None else sorted(int(v) for v in tmp["k"].unique())

    oracle_scores: list[float] = []
    ml_scores: list[float] = []
    exact_hits = 0
    within_1 = 0

    for _, grp in tmp.groupby("sketch_id"):
        o_row = grp.loc[grp["ai_score"].idxmax()]
        p_row = grp.loc[grp["pred"].idxmax()]
        oracle_scores.append(float(o_row["ai_score"]))
        ml_scores.append(float(p_row["ai_score"]))
        if int(p_row["k"]) == int(o_row["k"]):
            exact_hits += 1
        if abs(ks.index(int(p_row["k"])) - ks.index(int(o_row["k"]))) <= 1:
            within_1 += 1

    fixed_means = {int(kv): float(tmp[tmp["k"] == kv]["ai_score"].mean()) for kv in ks}
    best_fixed_k = max(fixed_means, key=lambda k: fixed_means[k])
    best_fixed_score = fixed_means[best_fixed_k]

    oracle_mean = float(np.mean(oracle_scores))
    ml_mean = float(np.mean(ml_scores))
    ml_regret = oracle_mean - ml_mean
    fixed_regret = oracle_mean - best_fixed_score
    regret_red_pct = (100.0 * (fixed_regret - ml_regret) / fixed_regret) if fixed_regret > 1e-9 else 0.0

    n_sk = len(oracle_scores)
    return {
        "num_sketches": n_sk,
        "num_rows": len(eval_df),
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "oracle_mean_score": oracle_mean,
        "ml_mean_score": ml_mean,
        "best_fixed_k": best_fixed_k,
        "best_fixed_mean_score": best_fixed_score,
        "fixed_means_by_k": fixed_means,
        "ml_regret": ml_regret,
        "fixed_regret": fixed_regret,
        "regret_reduction_vs_best_fixed_pct": regret_red_pct,
        "exact_k_match_pct": 100.0 * exact_hits / max(n_sk, 1),
        "within_1_k_bin_pct": 100.0 * within_1 / max(n_sk, 1),
    }


def _train_select_and_refit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    random_state: int = 42,
) -> tuple[str, Pipeline, dict, Pipeline]:
    """
    Fits all candidate models on `train_df`, evaluates on `val_df`, selects the
    best model by lowest Validation RMSE, and refits the winning architecture on
    `train_df + val_df` for final held-out Test evaluation.
    """
    X_cols = feature_cols + ["k_val", "log_k"]
    X_tr = train_df[X_cols].to_numpy(dtype=float)
    y_tr = train_df["ai_score"].to_numpy(dtype=float)
    X_va = val_df[X_cols].to_numpy(dtype=float)

    candidates = _candidate_score_pipelines(random_state=random_state)
    val_leaderboard: dict[str, dict] = {}
    fitted_train_only: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_tr, y_tr)
        pred_va = pipe.predict(X_va)
        val_leaderboard[name] = evaluate_score_predictions(val_df, pred_va)
        fitted_train_only[name] = pipe

    winner_name = min(val_leaderboard, key=lambda n: val_leaderboard[n]["rmse"])

    # Refit winning pipeline on Train + Val before evaluating on untouched Held-Out Test
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    X_tv = trainval_df[X_cols].to_numpy(dtype=float)
    y_tv = trainval_df["ai_score"].to_numpy(dtype=float)
    winner_refit = _candidate_score_pipelines(random_state=random_state)[winner_name]
    winner_refit.fit(X_tv, y_tv)

    return winner_name, winner_refit, val_leaderboard, fitted_train_only[winner_name]


def _save_model_bundle(
    pipe: Pipeline,
    feature_cols: list[str],
    model_name: str,
    train_regime: str,
    save_path: Path,
) -> None:
    """Saves a bundle directly compatible with `train_k_regressor.predict_optimal_k`."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "mode": "score",
        "model_name": model_name,
        "train_regime": train_regime,
        "model": pipe,
        "sketch_feature_columns": list(feature_cols),
        "feature_columns": list(feature_cols) + ["k", "log_k"],
        "k_grid": list(range(10, 321, 5)),
    }
    joblib.dump(bundle, save_path, compress=3)


def _plot_cross_domain_summary(
    qd_df: pd.DataFrame,
    tb_df: pd.DataFrame,
    matrix: dict[str, dict[str, dict]],
    combined_pipe: Pipeline,
    feature_cols: list[str],
    save_path: Path,
) -> None:
    """Generates a 4-panel publication-grade cross-domain benchmark figure."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=180)
    fig.patch.set_facecolor("white")

    k_order = [15, 35, 75, 150, 300]
    x_pos = np.arange(len(k_order))

    # Panel A: Domain Comparison of Gemini 1-100 Score Curves
    ax = axes[0, 0]
    qd_means = [qd_df[qd_df["k"] == kv]["ai_score"].mean() for kv in k_order]
    qd_stds = [qd_df[qd_df["k"] == kv]["ai_score"].std() for kv in k_order]
    tb_means = [tb_df[tb_df["k"] == kv]["ai_score"].mean() for kv in k_order]
    tb_stds = [tb_df[tb_df["k"] == kv]["ai_score"].std() for kv in k_order]

    ax.errorbar(x_pos - 0.08, qd_means, yerr=qd_stds, fmt="-o", color="#2563eb", linewidth=2.2, markersize=7, capsize=4, label=f"Quick, Draw! ({qd_df['sketch_id'].nunique()} sketches)")
    ax.errorbar(x_pos + 0.08, tb_means, yerr=tb_stds, fmt="-s", color="#ea580c", linewidth=2.2, markersize=7, capsize=4, label=f"TU-Berlin ({tb_df['sketch_id'].nunique()} sketches)")
    for pos, qm, tm in zip(x_pos, qd_means, tb_means):
        if qm >= tm:
            ax.text(pos - 0.08, qm + 2.0, f"{qm:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1d4ed8")
            ax.text(pos + 0.08, tm - 2.6, f"{tm:.1f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#c2410c")
        else:
            ax.text(pos - 0.08, qm - 2.6, f"{qm:.1f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#1d4ed8")
            ax.text(pos + 0.08, tm + 2.0, f"{tm:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#c2410c")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"K={k}" for k in k_order])
    ax.set_ylim(28, 86)
    ax.set_ylabel("Gemini Aesthetic Quality Score (1–100)")
    ax.set_title("A. Domain Shift: Gemini Score Curves by Dataset", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)

    # Panel B: 3x3 Cross-Domain Held-Out Test R^2 Heatmap
    ax = axes[0, 1]
    regimes = ["quickdraw_only", "tuberlin_only", "combined"]
    regime_labels = ["Train:\nQuick, Draw!", "Train:\nTU-Berlin", "Train:\nCombined"]
    test_sets = ["quickdraw_test", "tuberlin_test", "combined_test"]
    test_labels = ["Test:\nQuick, Draw!", "Test:\nTU-Berlin", "Test:\nCombined"]

    r2_grid = np.array([[matrix[r][t]["r2"] for t in test_sets] for r in regimes])
    mae_grid = np.array([[matrix[r][t]["mae"] for t in test_sets] for r in regimes])
    im = ax.imshow(r2_grid, cmap="YlGnBu", vmin=max(0.0, r2_grid.min() - 0.05), vmax=min(0.75, r2_grid.max() + 0.05))
    ax.set_xticks(range(3))
    ax.set_xticklabels(test_labels, fontsize=9.5)
    ax.set_yticks(range(3))
    ax.set_yticklabels(regime_labels, fontsize=9.5)
    for i in range(3):
        for j in range(3):
            val = r2_grid[i, j]
            mae_v = mae_grid[i, j]
            txt_color = "white" if val > (r2_grid.min() + r2_grid.max()) * 0.55 else "#0f172a"
            ax.text(j, i, f"R² = {val:.3f}\nMAE = {mae_v:.2f}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_color)
    ax.set_title("B. 3×3 Cross-Domain Held-Out Test Matrix (R² & MAE)", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Held-Out Test R²")

    # Panel C: Held-Out Test Achieved Gemini Score Comparison
    ax = axes[1, 0]
    x = np.arange(3)
    w = 0.16
    best_fixed_vals = [matrix["combined"][t]["best_fixed_mean_score"] for t in test_sets]
    qd_model_vals = [matrix["quickdraw_only"][t]["ml_mean_score"] for t in test_sets]
    tb_model_vals = [matrix["tuberlin_only"][t]["ml_mean_score"] for t in test_sets]
    comb_model_vals = [matrix["combined"][t]["ml_mean_score"] for t in test_sets]
    oracle_vals = [matrix["combined"][t]["oracle_mean_score"] for t in test_sets]

    series = [
        ("Best Fixed K", best_fixed_vals, "#94a3b8"),
        ("QD-Only ML", qd_model_vals, "#3b82f6"),
        ("TU-Berlin-Only ML", tb_model_vals, "#f97316"),
        ("Combined ML", comb_model_vals, "#16a34a"),
        ("Gemini Oracle", oracle_vals, "#0f172a"),
    ]
    for idx, (lbl, vals, col) in enumerate(series):
        offset = (idx - 2) * w
        bars = ax.bar(x + offset, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(["Quick, Draw! Test", "TU-Berlin Test", "Combined Test"], fontsize=9.5)
    ax.set_ylim(58, 78.5)
    ax.set_ylabel("Mean Achieved Gemini Score (Held-Out Test)")
    ax.set_title("C. Held-Out Test K-Selection Quality vs. Baselines", fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", fontsize=8, ncol=3, framealpha=0.95)

    # Panel D: Top 10 Pre-Fourier Features (Combined Model)
    ax = axes[1, 1]
    reg = list(combined_pipe.named_steps.values())[-1]
    all_names = list(feature_cols) + ["k", "log_k"]
    if hasattr(reg, "feature_importances_"):
        imps = reg.feature_importances_
    else:
        imps = np.abs(reg.coef_)
    sketch_feats = [(f, float(imp)) for f, imp in zip(all_names, imps) if f not in ("k", "log_k")]
    sketch_feats.sort(key=lambda item: item[1], reverse=True)
    top10 = sketch_feats[:10][::-1]
    ax.barh([item[0] for item in top10], [item[1] for item in top10], color="#16a34a", alpha=0.88)
    ax.set_xlabel("Combined Model Feature Importance")
    ax.set_title("D. Top 10 Domain-Invariant Pre-Fourier Sketch Features", fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.tick_params(axis="y", labelsize=8.8)

    plt.suptitle(
        "Cross-Domain Fourier Cutoff (K) Regression Benchmark: Google Quick, Draw! vs. TU-Berlin (Strict 60/20/20 Train/Val/Test Split)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_cross_domain_benchmark(
    quickdraw_dir: str | Path,
    tuberlin_dir: str | Path,
    output_dir: str | Path = "data/k_selection_model",
    figure_path: str | Path = "docs/assets/cross_domain_k_benchmark.png",
    random_state: int = 42,
) -> dict:
    """Runs the full Train / Val / Held-Out Test benchmark across QD, TU-Berlin, and Combined."""
    qd_dir = Path(quickdraw_dir)
    tb_dir = Path(tuberlin_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qd_df, qd_meta, qd_cols = _load_domain_frames(
        qd_dir / "features.csv", qd_dir / "ai_scores.csv", qd_dir / "ai_best_k.csv", domain="quickdraw"
    )
    tb_df, tb_meta, tb_cols = _load_domain_frames(
        tb_dir / "features.csv", tb_dir / "ai_scores.csv", tb_dir / "ai_best_k.csv", domain="tuberlin"
    )
    feature_cols = [c for c in qd_cols if c in tb_cols]

    qd_splits = stratified_group_three_way_split(qd_meta, 0.60, 0.20, random_state=random_state)
    tb_splits = stratified_group_three_way_split(tb_meta, 0.60, 0.20, random_state=random_state)

    def _subset(df: pd.DataFrame, id_set: set[str]) -> pd.DataFrame:
        return df[df["sketch_id"].isin(id_set)].reset_index(drop=True)

    qd_tr, qd_va, qd_te = _subset(qd_df, qd_splits["train"]), _subset(qd_df, qd_splits["val"]), _subset(qd_df, qd_splits["test"])
    tb_tr, tb_va, tb_te = _subset(tb_df, tb_splits["train"]), _subset(tb_df, tb_splits["val"]), _subset(tb_df, tb_splits["test"])

    comb_tr = pd.concat([qd_tr, tb_tr], ignore_index=True)
    comb_va = pd.concat([qd_va, tb_va], ignore_index=True)
    comb_te = pd.concat([qd_te, tb_te], ignore_index=True)

    regimes = {
        "quickdraw_only": (qd_tr, qd_va, out_dir / "k_selector_quickdraw.joblib"),
        "tuberlin_only": (tb_tr, tb_va, out_dir / "k_selector_tuberlin.joblib"),
        "combined": (comb_tr, comb_va, out_dir / "k_selector_combined.joblib"),
    }
    test_sets = {
        "quickdraw_test": qd_te,
        "tuberlin_test": tb_te,
        "combined_test": comb_te,
    }

    X_cols = feature_cols + ["k_val", "log_k"]
    validation_summary: dict[str, dict] = {}
    test_matrix: dict[str, dict[str, dict]] = {}
    trained_pipes: dict[str, Pipeline] = {}

    for regime_name, (tr_df, va_df, model_path) in regimes.items():
        winner_name, winner_refit, val_lb, _ = _train_select_and_refit(
            tr_df, va_df, feature_cols, random_state=random_state
        )
        trained_pipes[regime_name] = winner_refit
        _save_model_bundle(winner_refit, feature_cols, winner_name, regime_name, model_path)

        validation_summary[regime_name] = {
            "selected_model": winner_name,
            "train_sketches": int(tr_df["sketch_id"].nunique()),
            "val_sketches": int(va_df["sketch_id"].nunique()),
            "val_winner_metrics": val_lb[winner_name],
            "val_leaderboard_rmse": {k: round(v["rmse"], 4) for k, v in val_lb.items()},
            "val_leaderboard_r2": {k: round(v["r2"], 4) for k, v in val_lb.items()},
        }

        test_matrix[regime_name] = {}
        for test_name, te_df in test_sets.items():
            preds = winner_refit.predict(te_df[X_cols].to_numpy(dtype=float))
            test_matrix[regime_name][test_name] = evaluate_score_predictions(te_df, preds)

    # Also evaluate Direct best_k (log K) regression under the exact same 60/20/20 splits
    best_k_summary: dict[str, dict] = {}
    for regime_name, (tr_meta, va_meta, te_meta) in {
        "quickdraw_only": (
            _subset(qd_meta, qd_splits["train"]),
            _subset(qd_meta, qd_splits["val"]),
            _subset(qd_meta, qd_splits["test"]),
        ),
        "tuberlin_only": (
            _subset(tb_meta, tb_splits["train"]),
            _subset(tb_meta, tb_splits["val"]),
            _subset(tb_meta, tb_splits["test"]),
        ),
        "combined": (
            pd.concat([_subset(qd_meta, qd_splits["train"]), _subset(tb_meta, tb_splits["train"])], ignore_index=True),
            pd.concat([_subset(qd_meta, qd_splits["val"]), _subset(tb_meta, tb_splits["val"])], ignore_index=True),
            pd.concat([_subset(qd_meta, qd_splits["test"]), _subset(tb_meta, tb_splits["test"])], ignore_index=True),
        ),
    }.items():
        X_tr_b = tr_meta[feature_cols].to_numpy(dtype=float)
        y_tr_b = np.log(tr_meta["score_weighted_k"].to_numpy(dtype=float))
        X_va_b = va_meta[feature_cols].to_numpy(dtype=float)
        y_va_b = np.log(va_meta["score_weighted_k"].to_numpy(dtype=float))
        X_te_b = te_meta[feature_cols].to_numpy(dtype=float)
        y_te_b = np.log(te_meta["score_weighted_k"].to_numpy(dtype=float))

        best_name, best_rmse = "", float("inf")
        for cname, cpipe in _candidate_score_pipelines(random_state=random_state).items():
            cpipe.fit(X_tr_b, y_tr_b)
            rmse_v = float(root_mean_squared_error(y_va_b, cpipe.predict(X_va_b)))
            if rmse_v < best_rmse:
                best_rmse = rmse_v
                best_name = cname

        tv_X = np.vstack([X_tr_b, X_va_b])
        tv_y = np.concatenate([y_tr_b, y_va_b])
        refit_b = _candidate_score_pipelines(random_state=random_state)[best_name]
        refit_b.fit(tv_X, tv_y)
        pred_te_logk = refit_b.predict(X_te_b)
        best_k_summary[regime_name] = {
            "selected_model": best_name,
            "val_rmse_log_k": best_rmse,
            "test_r2_log_k": float(r2_score(y_te_b, pred_te_logk)),
            "test_rmse_log_k": float(root_mean_squared_error(y_te_b, pred_te_logk)),
            "test_mae_k": float(mean_absolute_error(np.exp(y_te_b), np.exp(pred_te_logk))),
        }

    # Save 4-panel figure
    _plot_cross_domain_summary(
        qd_df=qd_df,
        tb_df=tb_df,
        matrix=test_matrix,
        combined_pipe=trained_pipes["combined"],
        feature_cols=feature_cols,
        save_path=Path(figure_path),
    )

    report = {
        "split_protocol": "Strict grouped & stratified 60% Train / 20% Validation / 20% Held-Out Test per domain (grouped by sketch_id)",
        "random_state": random_state,
        "dataset_sizes": {
            "quickdraw": {
                "total_sketches": int(qd_df["sketch_id"].nunique()),
                "train": len(qd_splits["train"]),
                "val": len(qd_splits["val"]),
                "test": len(qd_splits["test"]),
                "mean_score_by_k": {int(k): round(float(v), 2) for k, v in qd_df.groupby("k")["ai_score"].mean().items()},
                "best_k_counts": {int(k): int(v) for k, v in qd_meta["best_k"].value_counts().sort_index().items()},
            },
            "tuberlin": {
                "total_sketches": int(tb_df["sketch_id"].nunique()),
                "train": len(tb_splits["train"]),
                "val": len(tb_splits["val"]),
                "test": len(tb_splits["test"]),
                "mean_score_by_k": {int(k): round(float(v), 2) for k, v in tb_df.groupby("k")["ai_score"].mean().items()},
                "best_k_counts": {int(k): int(v) for k, v in tb_meta["best_k"].value_counts().sort_index().items()},
            },
        },
        "validation_model_selection": validation_summary,
        "held_out_test_matrix_score_mode": test_matrix,
        "held_out_test_direct_weighted_k_mode": best_k_summary,
    }

    report_path = out_dir / "cross_domain_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Cross-Domain Held-Out Test Matrix (Score Surface Mode) ===")
    for reg_name in ["quickdraw_only", "tuberlin_only", "combined"]:
        sel = validation_summary[reg_name]["selected_model"]
        vr2 = validation_summary[reg_name]["val_winner_metrics"]["r2"]
        print(f"\nRegime: {reg_name} (Val winner: {sel}, Val R²={vr2:.3f})")
        for tname in ["quickdraw_test", "tuberlin_test", "combined_test"]:
            m = test_matrix[reg_name][tname]
            print(
                f"  -> {tname:<15s}: R²={m['r2']:.3f} | MAE={m['mae']:.2f} | "
                f"ML={m['ml_mean_score']:.2f} vs Fixed(K={m['best_fixed_k']})={m['best_fixed_mean_score']:.2f} "
                f"(Oracle={m['oracle_mean_score']:.2f}, RegretRed={m['regret_reduction_vs_best_fixed_pct']:+.1f}%, "
                f"Exact={m['exact_k_match_pct']:.1f}%, ±1Bin={m['within_1_k_bin_pct']:.1f}%)"
            )
    print(f"\nSaved benchmark report to '{report_path}' and figure to '{figure_path}'.")
    return report


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run strict Train/Val/Test cross-domain K-selection benchmark (Quick, Draw! vs TU-Berlin vs Combined)."
    )
    parser.add_argument("--quickdraw-dir", default="outputs/quickdraw_dataset")
    parser.add_argument("--tuberlin-dir", default="outputs/tuberlin_dataset")
    parser.add_argument("--output-dir", default="data/k_selection_model")
    parser.add_argument("--figure-path", default="docs/assets/cross_domain_k_benchmark.png")
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    args = _build_cli().parse_args()
    run_cross_domain_benchmark(
        quickdraw_dir=args.quickdraw_dir,
        tuberlin_dir=args.tuberlin_dir,
        output_dir=args.output_dir,
        figure_path=args.figure_path,
        random_state=args.seed,
    )
