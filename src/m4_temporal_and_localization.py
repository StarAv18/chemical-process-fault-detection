"""Milestone 4: Causal Sliding-Window Temporal Autoencoder & Fault Localization.

Builds strictly causal trailing windows (W = 20 steps = 60 min) within each run_id,
trains a symmetric bottleneck MLPRegressor Temporal Autoencoder strictly on
normal_train (1..350 fit / 351..500 empirical Q_AE,0.01 threshold calibration),
evaluates against M2 PCA and M3 Isolation Forest under identical c = 3 persistence,
and computes PCA residual, Temporal AE reconstruction, and SHAP TreeExplainer
variable attributions across representative faults [1, 4, 8, 13, 15].
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig_project02"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import yaml

from src.m0_data_audit import TEP_XMEAS_DESCRIPTIONS, TEP_XMV_DESCRIPTIONS
from src.m1_build_protocol import FEATURE_COLUMNS
from src.m2_classical_baselines import (
    _aggregate_fault_group,
    _evaluate_normal_burden,
    apply_persistence_filter,
    compute_run_detection_delay,
)
from src.m3_ml_detection_diagnosis import engineer_causal_features

VAR_DESC_MAP: dict[str, str] = {
    col: desc for col, desc, _ in (TEP_XMEAS_DESCRIPTIONS + TEP_XMV_DESCRIPTIONS)
}


def load_m4_config(config_path: Path) -> dict[str, Any]:
    """Load Milestone 4 YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_causal_flattened_windows(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLUMNS,
    window_length: int = 20,
    stride: int = 1,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build strictly causal, within-run flattened windows [t-W+1 .. t] -> (N_win, W*p)."""
    if window_length < 1 or stride < 1:
        raise ValueError("window_length and stride must be >= 1")

    windows_list: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for run_id, grp in df.groupby("run_id", sort=False):
        g = grp.sort_values("sample_idx").reset_index(drop=True)
        samples = g["sample_idx"].to_numpy(dtype=np.int64)
        if len(samples) < window_length:
            continue
        if not np.all(np.diff(samples) == 1):
            raise ValueError(f"Non-contiguous sample_idx in run {run_id}")

        X = g[feature_cols].to_numpy(dtype=np.float64)
        roles = g["evaluation_role"].to_numpy()
        faults = g["fault_id"].to_numpy(dtype=np.int64)
        active = g["is_fault_active"].to_numpy(dtype=np.int64)
        unseen = g["is_unseen_fault_holdout"].to_numpy(dtype=bool)
        split_orig = g["split_origin"].to_numpy()

        for end_pos in range(window_length - 1, len(samples), stride):
            start_pos = end_pos - window_length + 1
            win_flat = X[start_pos : end_pos + 1].reshape(-1)
            windows_list.append(win_flat)
            meta_rows.append(
                {
                    "run_id": str(run_id),
                    "split_origin": str(split_orig[end_pos]),
                    "evaluation_role": str(roles[end_pos]),
                    "fault_id": int(faults[end_pos]),
                    "is_fault_active": int(active[end_pos]),
                    "is_unseen_fault_holdout": bool(unseen[end_pos]),
                    "start_sample": int(samples[start_pos]),
                    "sample_idx": int(samples[end_pos]),
                }
            )

    if not windows_list:
        return np.empty((0, window_length * len(feature_cols)), dtype=np.float64), pd.DataFrame(meta_rows)

    return np.vstack(windows_list), pd.DataFrame(meta_rows)


def fit_temporal_autoencoder(
    df_normal_train: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit StandardScaler and bottleneck Temporal AE strictly on normal_train (1..350 fit -> 351..500 threshold)."""
    if df_normal_train.empty:
        raise ValueError("df_normal_train is empty")
    if (df_normal_train["split_origin"] == "test_file").any():
        raise RuntimeError("Leakage guard: test_file rows passed to fit_temporal_autoencoder!")
    if (df_normal_train["fault_id"] != 0).any():
        raise RuntimeError("Leakage guard: faulty rows passed to fit_temporal_autoencoder!")

    ae_cfg = cfg["temporal_autoencoder"]
    W = int(ae_cfg["window_length"])
    stride = int(ae_cfg["stride"])

    # Fit base scaler strictly on normal_train_fit (d00 samples 1..350)
    fit_df = df_normal_train[df_normal_train["sub_segment_role"] == "normal_train_fit"].sort_values("sample_idx")
    scaler = StandardScaler()
    scaler.fit(fit_df[feature_cols].to_numpy(dtype=np.float64))

    # Standardize entire normal_train chronologically using 1..350 scaler, then build causal windows
    norm_sorted = df_normal_train.sort_values("sample_idx").copy()
    norm_sorted[feature_cols] = scaler.transform(norm_sorted[feature_cols].to_numpy(dtype=np.float64))
    X_win_all, meta_all = build_causal_flattened_windows(norm_sorted, feature_cols, window_length=W, stride=stride)

    fit_mask = (meta_all["sample_idx"] <= int(fit_df["sample_idx"].max())).to_numpy()
    val_mask = ~fit_mask

    X_win_fit = X_win_all[fit_mask]
    X_win_val = X_win_all[val_mask]

    ae_model = MLPRegressor(
        hidden_layer_sizes=tuple(int(h) for h in ae_cfg["hidden_layer_sizes"]),
        activation=str(ae_cfg["activation"]),
        alpha=float(ae_cfg["alpha_l2"]),
        solver="adam",
        max_iter=int(ae_cfg["max_iter"]),
        tol=float(ae_cfg["tol"]),
        random_state=int(ae_cfg["random_state"]),
    )
    ae_model.fit(X_win_fit, X_win_fit)

    # Calibrate empirical Q_AE limit on out-of-sample normal_val windows (ending in 351..500)
    val_recon = ae_model.predict(X_win_val)
    val_var_err, val_q_ae = compute_window_var_reconstruction_errors(X_win_val, val_recon, W, len(feature_cols))
    quant = float(ae_cfg["calibration_quantile"])
    q_ae_limit = float(np.quantile(val_q_ae, quant))

    return {
        "scaler": scaler,
        "ae_model": ae_model,
        "feature_cols": list(feature_cols),
        "window_length": W,
        "q_ae_limit": q_ae_limit,
        "calibration_quantile": quant,
        "n_fit_windows": int(X_win_fit.shape[0]),
        "n_val_windows": int(X_win_val.shape[0]),
        "val_q_ae_scores": val_q_ae,
        "val_var_err_mean": val_var_err.mean(axis=0),
    }


def compute_window_var_reconstruction_errors(
    X_win_true: np.ndarray,
    X_win_pred: np.ndarray,
    window_length: int,
    n_features: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-variable mean squared reconstruction error across W steps so sum_j e_j == Q_AE."""
    sq_err = (X_win_true - X_win_pred) ** 2
    reshaped = sq_err.reshape(len(X_win_true), window_length, n_features)
    per_var_err = reshaped.mean(axis=1)  # (N_win, n_features)
    total_q_ae = per_var_err.sum(axis=1) # Exact sum across 52 variables
    return per_var_err, total_q_ae


def score_run_with_temporal_ae(
    run_df: pd.DataFrame,
    ae_bundle: dict[str, Any],
    consecutive_samples: int = 3,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Score a single run_df chronologically using the trained Temporal Autoencoder."""
    g = run_df.sort_values("sample_idx").reset_index(drop=True)
    feat_cols = ae_bundle["feature_cols"]
    W = ae_bundle["window_length"]

    g_scaled = g.copy()
    g_scaled[feat_cols] = ae_bundle["scaler"].transform(g[feat_cols].to_numpy(dtype=np.float64))
    X_win, meta = build_causal_flattened_windows(g_scaled, feat_cols, window_length=W, stride=1)

    recon = ae_bundle["ae_model"].predict(X_win)
    per_var_err, q_ae = compute_window_var_reconstruction_errors(X_win, recon, W, len(feat_cols))

    # Align window scores back to all sample_idx (1..W-1 have no full window -> False/0.0)
    n_total = len(g)
    full_q = np.zeros(n_total, dtype=np.float64)
    full_raw = np.zeros(n_total, dtype=bool)
    full_var_err = np.zeros((n_total, len(feat_cols)), dtype=np.float64)

    target_idx = meta["sample_idx"].to_numpy(dtype=np.int64) - 1
    full_q[target_idx] = q_ae
    full_raw[target_idx] = q_ae > ae_bundle["q_ae_limit"]
    full_var_err[target_idx] = per_var_err

    full_conf = apply_persistence_filter(full_raw, consecutive_samples=consecutive_samples)

    out = g[["run_id", "fault_id", "sample_idx", "time_minutes", "is_fault_active", "is_unseen_fault_holdout", "evaluation_role"]].copy()
    out["q_ae_score"] = full_q
    out["alarm_temporal_ae_raw"] = full_raw
    out["alarm_temporal_ae_confirmed"] = full_conf
    return out, full_var_err


def compute_fault_localization_attributions(
    traj_raw: pd.DataFrame,
    ae_bundle: dict[str, Any],
    ae_var_err_by_run: dict[str, np.ndarray],
    m2_models_dir: Path,
    m3_models_dir: Path,
    rep_fault_ids: list[int],
    shap_sample_per_fault: int = 120,
    onset_sample: int = 161,
) -> pd.DataFrame:
    """Compute PCA Q residual, Temporal AE error, and M3 XGBoost SHAP variable attributions."""
    m2_scaler = joblib.load(m2_models_dir / "scaler.joblib")
    m2_pca = joblib.load(m2_models_dir / "pca_model.joblib")
    m2_thresh = json.loads((m2_models_dir / "thresholds.json").read_text(encoding="utf-8"))
    k_pcs = int(m2_thresh["n_components"])
    P = m2_pca.components_[:k_pcs, :].T  # (52, k)

    m3_diag_bundle = joblib.load(m3_models_dir / "diagnosis_classifiers.joblib")
    xgb_diag = m3_diag_bundle["xgb_diag"]
    le = m3_diag_bundle["label_encoder"]
    m3_feat_cols = m3_diag_bundle["feature_cols"]

    # Engineer M3 causal features cleanly across runs for SHAP attribution lookup
    traj_m3, _ = engineer_causal_features(traj_raw, base_cols=FEATURE_COLUMNS, rolling_window=10)
    explainer = shap.TreeExplainer(xgb_diag)

    # Group 208 M3 features back into their 52 base sensor names
    feat_to_base_idx: list[int] = []
    base_to_idx = {c: i for i, c in enumerate(FEATURE_COLUMNS)}
    for fname in m3_feat_cols:
        base_name = fname.split("_diff1")[0].split("_rmean")[0].split("_rstd")[0]
        feat_to_base_idx.append(base_to_idx[base_name])
    feat_to_base_idx_arr = np.array(feat_to_base_idx, dtype=np.int64)

    rows: list[dict[str, Any]] = []
    for fid in rep_fault_ids:
        rid = f"test_f{fid:02d}"
        run_raw = traj_raw[traj_raw["run_id"] == rid].sort_values("sample_idx").reset_index(drop=True)
        active_mask = (run_raw["sample_idx"] >= onset_sample).to_numpy()

        # 1. PCA Q per-variable residual contribution on active fault steps
        Z = m2_scaler.transform(run_raw[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
        pca_resid = (Z - (Z @ P) @ P.T) ** 2  # (960, 52)
        pca_mean_contrib = pca_resid[active_mask].mean(axis=0)
        pca_share = pca_mean_contrib / max(float(pca_mean_contrib.sum()), 1e-12)

        # 2. Temporal AE per-variable reconstruction error on active fault steps
        ae_var_err = ae_var_err_by_run[rid]
        ae_mean_contrib = ae_var_err[active_mask].mean(axis=0)
        ae_share = ae_mean_contrib / max(float(ae_mean_contrib.sum()), 1e-12)

        # 3. M3 XGBoost SHAP TreeExplainer attributions (aggregated across raw+diff1+rmean+rstd -> 52 base vars)
        run_m3 = traj_m3[(traj_m3["run_id"] == rid) & (traj_m3["sample_idx"] >= onset_sample)].sort_values("sample_idx")
        if len(run_m3) > shap_sample_per_fault:
            step = max(1, len(run_m3) // shap_sample_per_fault)
            run_m3_sub = run_m3.iloc[::step].iloc[:shap_sample_per_fault]
        else:
            run_m3_sub = run_m3

        X_sub = run_m3_sub[m3_feat_cols].to_numpy(dtype=np.float64)
        pred_cls_idx = np.argmax(xgb_diag.predict_proba(X_sub), axis=1)
        shap_vals = explainer.shap_values(X_sub)
        # shap 0.54 returns ndarray (N, F, C) or list of C arrays (N, F)
        if isinstance(shap_vals, list):
            shap_arr = np.stack(shap_vals, axis=-1)
        else:
            shap_arr = np.asarray(shap_vals)

        # Use true seen class if fault in seen classes; otherwise use predicted closest seen class
        if fid in set(int(c) for c in le.classes_):
            target_cls = int(le.transform([fid])[0])
            sample_shap = np.abs(shap_arr[:, :, target_cls])
            shap_mode = "true_seen_class"
        else:
            sample_shap = np.abs(shap_arr[np.arange(len(X_sub)), :, pred_cls_idx])
            shap_mode = "predicted_closest_seen_class_unseen_holdout"

        mean_feat_shap = sample_shap.mean(axis=0)  # (208,)
        base_shap = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
        np.add.at(base_shap, feat_to_base_idx_arr, mean_feat_shap)
        shap_share = base_shap / max(float(base_shap.sum()), 1e-12)

        for j, var_name in enumerate(FEATURE_COLUMNS):
            rows.append(
                {
                    "fault_id": int(fid),
                    "is_unseen_fault_holdout": fid in {1, 8, 13},
                    "variable": var_name,
                    "physical_description": VAR_DESC_MAP.get(var_name, var_name),
                    "pca_residual_mean": float(pca_mean_contrib[j]),
                    "pca_residual_share": float(pca_share[j]),
                    "temporal_ae_err_mean": float(ae_mean_contrib[j]),
                    "temporal_ae_err_share": float(ae_share[j]),
                    "xgb_shap_abs_mean": float(base_shap[j]),
                    "xgb_shap_share": float(shap_share[j]),
                    "shap_attribution_mode": shap_mode,
                }
            )

    return pd.DataFrame(rows)


def plot_temporal_ae_vs_pca(
    m2_metrics: dict[str, Any],
    m3_metrics: dict[str, Any],
    m4_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot Normal FAR, Seen Recall, Unseen Recall, and Hard-Fault Recall comparing M2/M3/M4."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m2_norm = m2_metrics["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_pca_combined_confirmed"]
    m2_seen = m2_metrics["seen_faults_summary"]["pca_combined_confirmed"]
    m2_unseen = m2_metrics["unseen_faults_summary"]["pca_combined_confirmed"]

    m3_norm = m3_metrics["detection"]["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_iforest_confirmed"]
    m3_seen = m3_metrics["detection"]["seen_faults_summary"]["iforest_confirmed"]
    m3_unseen = m3_metrics["detection"]["unseen_faults_summary"]["iforest_confirmed"]

    m4_norm = m4_metrics["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_temporal_ae_confirmed"]
    m4_seen = m4_metrics["seen_faults_summary"]["temporal_ae_confirmed"]
    m4_unseen = m4_metrics["unseen_faults_summary"]["temporal_ae_confirmed"]

    categories = ["Normal FAR (%)\n(Lower Better)", "Seen Recall (%)\n(18 Faults)", "Unseen Recall (%)\n(IDV 1, 8, 13)", "Hard Faults Recall (%)\n(IDV 3, 9, 15)"]
    m2_vals = [m2_norm["far_pct"], m2_seen["mean_recall_pct"], m2_unseen["mean_recall_pct"], m4_metrics["hard_fault_comparison"]["pca_combined_mean_recall_pct"]]
    m3_vals = [m3_norm["far_pct"], m3_seen["mean_recall_pct"], m3_unseen["mean_recall_pct"], m4_metrics["hard_fault_comparison"]["iforest_mean_recall_pct"]]
    m4_vals = [m4_norm["far_pct"], m4_seen["mean_recall_pct"], m4_unseen["mean_recall_pct"], m4_metrics["hard_fault_comparison"]["temporal_ae_mean_recall_pct"]]

    x = np.arange(len(categories))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.bar(x - w, m2_vals, width=w, label="M2 PCA ($T^2$ or $Q$)", color="#1f77b4")
    ax.bar(x, m3_vals, width=w, label="M3 Isolation Forest", color="#2ca02c")
    ax.bar(x + w, m4_vals, width=w, label="M4 Temporal AE (W=20)", color="#ff7f0e")

    for offset, vals in [(-w, m2_vals), (0, m3_vals), (w, m4_vals)]:
        for xi, val in zip(x + offset, vals):
            ax.text(xi, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Normal-Only Detectors (c = 3 Persistence): M2 PCA vs. M3 IForest vs. M4 Temporal AE")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_localization_heatmap(attr_df: pd.DataFrame, out_path: Path) -> None:
    """Plot top attributed variables' Temporal AE share vs SHAP share across faults [1,4,8,13,15]."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Select top 12 union variables by max(temporal_ae_err_share, xgb_shap_share)
    score = attr_df.groupby("variable")[["temporal_ae_err_share", "xgb_shap_share"]].max().max(axis=1)
    top_vars = score.sort_values(ascending=False).head(12).index.tolist()
    faults = sorted(attr_df["fault_id"].unique())

    ae_mat = (
        attr_df[attr_df["variable"].isin(top_vars)]
        .pivot(index="variable", columns="fault_id", values="temporal_ae_err_share")
        .loc[top_vars, faults]
        .to_numpy()
    )
    shap_mat = (
        attr_df[attr_df["variable"].isin(top_vars)]
        .pivot(index="variable", columns="fault_id", values="xgb_shap_share")
        .loc[top_vars, faults]
        .to_numpy()
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.0), sharey=True)
    for ax, mat, title in [
        (axes[0], ae_mat * 100.0, "Temporal AE Reconstruction Error Share (%)"),
        (axes[1], shap_mat * 100.0, "M3 XGBoost |SHAP| Statistical Association Share (%)"),
    ]:
        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(np.arange(len(faults)))
        ax.set_xticklabels([f"IDV {f}" for f in faults])
        ax.set_title(title, fontsize=10)
        for i in range(len(top_vars)):
            for j in range(len(faults)):
                if mat[i, j] >= 3.0:
                    ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7.5, color="black")

    axes[0].set_yticks(np.arange(len(top_vars)))
    axes[0].set_yticklabels([f"{v} ({VAR_DESC_MAP.get(v, '')[:24]})" for v in top_vars], fontsize=8.5)
    fig.suptitle("Statistical Fault Localization Across Representative Faults (Not Proven Causal Root Cause)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def render_m4_report(
    metrics: dict[str, Any],
    m2_metrics: dict[str, Any],
    m3_metrics: dict[str, Any],
    attr_df: pd.DataFrame,
) -> str:
    """Render reports/m4_temporal_and_localization_report.md."""
    ae_norm = metrics["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_temporal_ae_confirmed"]
    ae_seen = metrics["seen_faults_summary"]["temporal_ae_confirmed"]
    ae_unseen = metrics["unseen_faults_summary"]["temporal_ae_confirmed"]
    m2_norm = m2_metrics["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_pca_combined_confirmed"]
    m2_seen = m2_metrics["seen_faults_summary"]["pca_combined_confirmed"]
    m2_unseen = m2_metrics["unseen_faults_summary"]["pca_combined_confirmed"]
    m3_norm = m3_metrics["detection"]["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_iforest_confirmed"]
    m3_seen = m3_metrics["detection"]["seen_faults_summary"]["iforest_confirmed"]
    m3_unseen = m3_metrics["detection"]["unseen_faults_summary"]["iforest_confirmed"]
    hf = metrics["hard_fault_comparison"]

    lines: list[str] = [
        "# Milestone 4 Report — Temporal Autoencoder & Variable-Attribution Fault Localization",
        "",
        f"- **Generated:** {metrics['generated_utc']}",
        f"- **Architecture:** Symmetric Bottleneck `MLPRegressor` (`1,040 -> {metrics['architecture']['hidden_layer_sizes']} -> 1,040`, `W = {metrics['architecture']['window_length']}` causal steps = `60` min)",
        f"- **Train & Calibration:** Fitted strictly on `normal_train` `1..350` (`{metrics['calibration']['n_fit_windows']}` windows); empirical $Q_{{\\text{{AE}}, 0.01}}$ = `{metrics['calibration']['q_ae_limit']:.4f}` calibrated on out-of-sample `d00` `351..500` (`{metrics['calibration']['n_val_windows']}` windows; val FAR = `{metrics['calibration']['internal_val_far_pct']:.2f}%`)",
        "",
        "## 1. Normal-Only Detector Benchmark (`c = 3` Persistence)",
        "",
        "| Model | Normal FAR (%) | Normal Events/100h | Seen Recall (%) | Seen Mean Delay (min) | Unseen (`1,8,13`) Recall (%) | Hard (`3,9,15`) Mean Recall (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| M2 PCA ($T^2 \\lor Q$) | {m2_norm['far_pct']:.2f}% | {m2_norm['events_per_100h']:.2f} | {m2_seen['mean_recall_pct']:.2f}% | {m2_seen['mean_delay_minutes_detected']:.1f} | {m2_unseen['mean_recall_pct']:.2f}% | {hf['pca_combined_mean_recall_pct']:.2f}% |",
        f"| M3 Isolation Forest | {m3_norm['far_pct']:.2f}% | {m3_norm['events_per_100h']:.2f} | {m3_seen['mean_recall_pct']:.2f}% | {m3_seen['mean_delay_minutes_detected']:.1f} | {m3_unseen['mean_recall_pct']:.2f}% | {hf['iforest_mean_recall_pct']:.2f}% |",
        f"| **M4 Temporal AE (`W=20`)** | **{ae_norm['far_pct']:.2f}%** | **{ae_norm['events_per_100h']:.2f}** | **{ae_seen['mean_recall_pct']:.2f}%** | **{ae_seen['mean_delay_minutes_detected']:.1f}** | **{ae_unseen['mean_recall_pct']:.2f}%** | **{hf['temporal_ae_mean_recall_pct']:.2f}%** |",
        "",
        "## 2. Variable-Attribution Fault Localization (Statistical Associations Only)",
        "",
        "> [!IMPORTANT]",
        "> **Causal Honesty Statement:** Residual error shares (`PCA Q`, `Temporal AE`) and `SHAP TreeExplainer` attributions measure **statistical associations** between sensor trajectories and anomaly/classifier outputs. Due to closed-loop PID feedback and gas recycle loops in TEP, downstream variables frequently exhibit strong statistical attribution even when the physical disturbance originated upstream; these rankings are **not** proven causal root causes.",
        "",
    ]

    for fid in sorted(attr_df["fault_id"].unique()):
        sub = attr_df[attr_df["fault_id"] == fid]
        top_ae = sub.sort_values("temporal_ae_err_share", ascending=False).head(3)
        top_pca = sub.sort_values("pca_residual_share", ascending=False).head(3)
        top_shap = sub.sort_values("xgb_shap_share", ascending=False).head(3)
        ae_str = ", ".join(f"`{r['variable']}` ({r['physical_description']}: {100*r['temporal_ae_err_share']:.1f}%)" for _, r in top_ae.iterrows())
        pca_str = ", ".join(f"`{r['variable']}` ({100*r['pca_residual_share']:.1f}%)" for _, r in top_pca.iterrows())
        shap_str = ", ".join(f"`{r['variable']}` ({r['physical_description']}: {100*r['xgb_shap_share']:.1f}%)" for _, r in top_shap.iterrows())
        holdout_note = " *(Unseen Holdout — SHAP reflects closest seen class)*" if fid in {1, 8, 13} else ""
        lines.extend(
            [
                f"### IDV {fid}{holdout_note}",
                f"- **Top Temporal AE Reconstruction Error:** {ae_str}",
                f"- **Top PCA $Q$ Residual:** {pca_str}",
                f"- **Top XGBoost |SHAP|:** {shap_str}",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Diagnostic Figures",
            "",
            "- [m4_temporal_ae_vs_pca_comparison.png](figures/m4_temporal_ae_vs_pca_comparison.png)",
            "- [m4_fault_localization_heatmap.png](figures/m4_fault_localization_heatmap.png)",
        ]
    )
    return "\n".join(lines) + "\n"


def run_m4_pipeline(config_path: Path) -> dict[str, Any]:
    """Execute Milestone 4 Temporal Autoencoder training, evaluation, and fault localization."""
    cfg = load_m4_config(config_path)
    inp = cfg["input"]
    ae_cfg = cfg["temporal_autoencoder"]
    loc_cfg = cfg["localization"]
    out = cfg["outputs"]
    sampling_min = float(inp["sampling_minutes"])
    onset_sample = int(inp["test_fault_onset_sample_1based"])
    c_persist = int(ae_cfg["consecutive_samples"])

    traj = pd.read_parquet(inp["trajectories_parquet"])
    normal_train_df = traj[traj["evaluation_role"] == "normal_train"].sort_values("sample_idx")

    ae_bundle = fit_temporal_autoencoder(normal_train_df, FEATURE_COLUMNS, cfg)
    val_flags = apply_persistence_filter(
        ae_bundle["val_q_ae_scores"] > ae_bundle["q_ae_limit"],
        consecutive_samples=c_persist,
    )
    val_far_pct = round(100.0 * float(np.mean(val_flags)), 4)

    # Evaluate on untouched test trajectories
    test_df = traj[traj["split_origin"] == "test_file"]
    scored_by_run: dict[str, pd.DataFrame] = {}
    var_err_by_run: dict[str, np.ndarray] = {}
    for run_id, grp in test_df.groupby("run_id", sort=True):
        sc, verr = score_run_with_temporal_ae(grp, ae_bundle, consecutive_samples=c_persist)
        scored_by_run[str(run_id)] = sc
        var_err_by_run[str(run_id)] = verr

    d00_te_sc = scored_by_run["test_f00"]
    prefault_segs = [sc[sc["sample_idx"] < onset_sample] for rid, sc in scored_by_run.items() if rid != "test_f00"]
    normal_burden = {
        "d00_te_only": _evaluate_normal_burden([d00_te_sc], ["alarm_temporal_ae_confirmed"], sampling_min),
        "all_untouched_normal": _evaluate_normal_burden([d00_te_sc] + prefault_segs, ["alarm_temporal_ae_confirmed"], sampling_min),
    }

    per_fault_rows: list[dict[str, Any]] = []
    for fid in range(1, 22):
        rid = f"test_f{fid:02d}"
        sc = scored_by_run[rid]
        is_unseen = bool(sc["is_unseen_fault_holdout"].iloc[0])
        res = compute_run_detection_delay(sc, "alarm_temporal_ae_confirmed", onset_sample_1based=onset_sample, sampling_minutes=sampling_min)
        per_fault_rows.append({"run_id": rid, "fault_id": fid, "is_unseen_fault_holdout": is_unseen, "detector": "temporal_ae_confirmed", **res})
    per_fault_df = pd.DataFrame(per_fault_rows)

    seen_summary = _aggregate_fault_group(per_fault_df[~per_fault_df["is_unseen_fault_holdout"]], ["temporal_ae_confirmed"])
    unseen_summary = _aggregate_fault_group(per_fault_df[per_fault_df["is_unseen_fault_holdout"]], ["temporal_ae_confirmed"])

    # Compare hard faults IDV 3, 9, 15 across M2, M3, M4
    m2_pf = pd.read_parquet("data/interim/m2_per_fault_detection.parquet")
    m3_pf = pd.read_parquet("data/interim/m3_per_fault_results.parquet")
    hard_ids = {3, 9, 15}
    hard_comp = {
        "pca_combined_mean_recall_pct": round(100.0 * float(m2_pf[(m2_pf["detector"] == "pca_combined_confirmed") & (m2_pf["fault_id"].isin(hard_ids))]["recall"].mean()), 2),
        "iforest_mean_recall_pct": round(100.0 * float(m3_pf[(m3_pf["detector"] == "iforest_confirmed") & (m3_pf["fault_id"].isin(hard_ids))]["recall"].mean()), 2),
        "temporal_ae_mean_recall_pct": round(100.0 * float(per_fault_df[per_fault_df["fault_id"].isin(hard_ids)]["recall"].mean()), 2),
        "per_hard_fault_temporal_ae": {
            int(r["fault_id"]): {"recall_pct": round(100.0 * r["recall"], 2), "delay_samples": r["delay_samples"]}
            for _, r in per_fault_df[per_fault_df["fault_id"].isin(hard_ids)].iterrows()
        },
    }

    # Variable attribution localization
    attr_df = compute_fault_localization_attributions(
        traj_raw=traj,
        ae_bundle=ae_bundle,
        ae_var_err_by_run=var_err_by_run,
        m2_models_dir=Path(inp["m2_models_dir"]),
        m3_models_dir=Path(inp["m3_models_dir"]),
        rep_fault_ids=[int(f) for f in loc_cfg["representative_fault_ids"]],
        shap_sample_per_fault=int(loc_cfg["shap_sample_per_fault"]),
        onset_sample=onset_sample,
    )

    m2_metrics = json.loads(Path(inp["m2_metrics_json"]).read_text(encoding="utf-8"))
    m3_metrics = json.loads(Path(inp["m3_metrics_json"]).read_text(encoding="utf-8"))

    metrics = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "architecture": {
            "window_length": int(ae_cfg["window_length"]),
            "input_dims": int(ae_cfg["window_length"]) * len(FEATURE_COLUMNS),
            "hidden_layer_sizes": list(ae_cfg["hidden_layer_sizes"]),
            "activation": str(ae_cfg["activation"]),
            "alpha_l2": float(ae_cfg["alpha_l2"]),
        },
        "calibration": {
            "n_fit_windows": ae_bundle["n_fit_windows"],
            "n_val_windows": ae_bundle["n_val_windows"],
            "calibration_quantile": ae_bundle["calibration_quantile"],
            "q_ae_limit": round(ae_bundle["q_ae_limit"], 6),
            "internal_val_far_pct": val_far_pct,
        },
        "untouched_test_normal_burden": normal_burden,
        "seen_faults_summary": seen_summary,
        "unseen_faults_summary": unseen_summary,
        "hard_fault_comparison": hard_comp,
    }

    models_dir = Path(out["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(ae_bundle, models_dir / "temporal_autoencoder.joblib")

    metrics_path = Path(out["metrics_json"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    attr_path = Path(out["attributions_parquet"])
    attr_path.parent.mkdir(parents=True, exist_ok=True)
    attr_df.to_parquet(attr_path, index=False)

    plot_temporal_ae_vs_pca(m2_metrics, m3_metrics, metrics, Path(out["fig_ae_vs_pca"]))
    plot_localization_heatmap(attr_df, Path(out["fig_localization_heatmap"]))

    report_path = Path(out["report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_m4_report(metrics, m2_metrics, m3_metrics, attr_df), encoding="utf-8")

    return {
        "metrics": metrics,
        "per_fault_df": per_fault_df,
        "attr_df": attr_df,
        "metrics_path": str(metrics_path),
        "attr_path": str(attr_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 4 Temporal Autoencoder & Localization.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m4_temporal_and_localization.yaml"),
        help="Path to M4 YAML configuration.",
    )
    args = parser.parse_args()
    res = run_m4_pipeline(args.config)
    m = res["metrics"]
    norm = m["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_temporal_ae_confirmed"]
    print(f"Temporal AE Q_AE,0.01={m['calibration']['q_ae_limit']:.4f} | Internal val FAR={m['calibration']['internal_val_far_pct']:.2f}%")
    print(f"Untouched Normal Test FAR={norm['far_pct']:.2f}% ({norm['alarm_events']} events, {norm['events_per_100h']:.2f}/100h)")
    print("Seen Faults (18):", json.dumps(m["seen_faults_summary"]))
    print("Unseen Faults (1,8,13):", json.dumps(m["unseen_faults_summary"]))
    print("Hard Faults (3,9,15):", json.dumps(m["hard_fault_comparison"]))
    print(f"Wrote: {res['metrics_path']}, {res['attr_path']}, {res['report_path']}")


if __name__ == "__main__":
    main()
