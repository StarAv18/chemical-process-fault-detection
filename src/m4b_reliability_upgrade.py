"""Milestone 4b: Multi-Horizon EWMA, Physical Differentials & Calibrated Two-Stage System.

Upgrades M3/M4 by:
1. Engineering strictly causal multi-horizon (W=10, W=20), EWMA (span=15), and
   TEP physical differential features within each run_id.
2. Calibrating a Two-Stage Detection Gate (Normal-Only Isolation Forest +
   Probability-Calibrated Supervised XGBoost) strictly on normal_train (d00 1..350 -> 351..500)
   to keep untouched normal FAR <= 2.5% while boosting recall on IDV 3, 9, 15 and IDV 1, 8, 13.
3. Training a tuned 18-class Diagnosis Ensemble (XGBoost + ExtraTrees + RandomForest)
   with causal trailing probability smoothing (W=5), evaluated via Macro-F1,
   Balanced Accuracy, Brier Score, ECE, and run-level accuracy.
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
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
import yaml

from src.m1_build_protocol import FEATURE_COLUMNS
from src.m2_classical_baselines import (
    _aggregate_fault_group,
    _evaluate_normal_burden,
    apply_persistence_filter,
    compute_pca_statistics,
    compute_run_detection_delay,
    fit_normal_scaler_and_pca,
)
from src.m3_ml_detection_diagnosis import _assert_normal_only_rows, _assert_supervised_train_rows

PHYSICAL_DIFF_NAMES: list[str] = [
    "phys_dp_reactor_sep",
    "phys_dp_sep_stripper",
    "phys_dt_reactor_cw",
    "phys_dt_sep_cw",
    "phys_reactor_temp_per_cw",
    "phys_total_feed_gas",
    "phys_gh_product_ratio",
]


def load_m4b_config(config_path: Path) -> dict[str, Any]:
    """Load Milestone 4b YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _compute_physical_differentials(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 7 process-informed TEP pressure drops, delta-Ts, and flow/product ratios."""
    out = pd.DataFrame(index=raw_df.index)
    out["phys_dp_reactor_sep"] = raw_df["xmeas_7"] - raw_df["xmeas_13"]
    out["phys_dp_sep_stripper"] = raw_df["xmeas_13"] - raw_df["xmeas_16"]
    out["phys_dt_reactor_cw"] = raw_df["xmeas_9"] - raw_df["xmeas_21"]
    out["phys_dt_sep_cw"] = raw_df["xmeas_11"] - raw_df["xmeas_22"]
    out["phys_reactor_temp_per_cw"] = raw_df["xmeas_9"] / np.maximum(raw_df["xmv_10"], 1.0)
    out["phys_total_feed_gas"] = raw_df["xmeas_1"] + raw_df["xmeas_4"] + raw_df["xmeas_5"]
    out["phys_gh_product_ratio"] = raw_df["xmeas_40"] / np.maximum(raw_df["xmeas_41"], 1.0)
    return out


def engineer_m4b_features(
    df: pd.DataFrame,
    base_cols: list[str] = FEATURE_COLUMNS,
    rolling_windows: list[int] = [10, 20],
    ewma_span: int = 15,
    include_diff1: bool = True,
    include_physical_differentials: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct strictly causal within-run multi-horizon, EWMA, and physical differential features."""
    if df.empty:
        return df.copy(), list(base_cols)

    feat_names: list[str] = list(base_cols)
    if include_diff1:
        feat_names.extend([f"{c}_diff1" for c in base_cols])
    for w in rolling_windows:
        feat_names.extend([f"{c}_rmean{w}" for c in base_cols])
        feat_names.extend([f"{c}_rstd{w}" for c in base_cols])
    feat_names.extend([f"{c}_ewma{ewma_span}" for c in base_cols])
    feat_names.extend([f"{c}_ewma{ewma_span}_dev" for c in base_cols])
    if include_physical_differentials:
        feat_names.extend(PHYSICAL_DIFF_NAMES)
        feat_names.extend([f"{p}_diff1" for p in PHYSICAL_DIFF_NAMES])
        feat_names.extend([f"{p}_rmean{max(rolling_windows)}" for p in PHYSICAL_DIFF_NAMES])

    blocks: list[pd.DataFrame] = []
    max_w = max(rolling_windows)
    for _, grp in df.groupby("run_id", sort=False):
        g = grp.sort_values("sample_idx").copy()
        raw = g[base_cols]
        extra: dict[str, np.ndarray] = {}

        if include_diff1:
            d1 = raw.diff(1).fillna(0.0)
            for c in base_cols:
                extra[f"{c}_diff1"] = d1[c].to_numpy(dtype=np.float64)

        for w in rolling_windows:
            rm = raw.rolling(window=w, min_periods=1).mean()
            rs = raw.rolling(window=w, min_periods=1).std(ddof=0).fillna(0.0)
            for c in base_cols:
                extra[f"{c}_rmean{w}"] = rm[c].to_numpy(dtype=np.float64)
                extra[f"{c}_rstd{w}"] = rs[c].to_numpy(dtype=np.float64)

        ewm_df = raw.ewm(span=ewma_span, adjust=False).mean()
        ewm_dev = raw - ewm_df
        for c in base_cols:
            extra[f"{c}_ewma{ewma_span}"] = ewm_df[c].to_numpy(dtype=np.float64)
            extra[f"{c}_ewma{ewma_span}_dev"] = ewm_dev[c].to_numpy(dtype=np.float64)

        if include_physical_differentials:
            phys_df = _compute_physical_differentials(raw)
            phys_d1 = phys_df.diff(1).fillna(0.0)
            phys_rm = phys_df.rolling(window=max_w, min_periods=1).mean()
            for p in PHYSICAL_DIFF_NAMES:
                extra[p] = phys_df[p].to_numpy(dtype=np.float64)
                extra[f"{p}_diff1"] = phys_d1[p].to_numpy(dtype=np.float64)
                extra[f"{p}_rmean{max_w}"] = phys_rm[p].to_numpy(dtype=np.float64)

        g = pd.concat([g, pd.DataFrame(extra, index=g.index)], axis=1)
        blocks.append(g)

    out_df = pd.concat(blocks, axis=0).sort_index()
    return out_df, feat_names


def fit_calibrated_two_stage_detector(
    df_normal_train: pd.DataFrame,
    df_sup_train: pd.DataFrame,
    feature_cols: list[str],
    unseen_fault_ids: set[int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit Stage 1 (Isolation Forest) & Stage 2 (Calibrated Binary XGB) strictly on d00 + supervised_train."""
    _assert_normal_only_rows(df_normal_train, "m4b_two_stage_normal")
    _assert_supervised_train_rows(df_sup_train, unseen_fault_ids, "m4b_two_stage_sup", allow_normal=False)

    det_cfg = cfg["detection_two_stage"]
    ewma_span = int(cfg["features"]["ewma_span"])
    norm_fit = df_normal_train[df_normal_train["sub_segment_role"] == "normal_train_fit"].sort_values("sample_idx")
    norm_val = df_normal_train[df_normal_train["sub_segment_role"] == "normal_val_internal"].sort_values("sample_idx")

    # Stage 1: Normal-Only EWMA-PCA (52 EWMA + 7 physical differentials) + Isolation Forest
    ewma_phys_cols = [f"{c}_ewma{ewma_span}" for c in FEATURE_COLUMNS] + PHYSICAL_DIFF_NAMES
    ewma_pca_cfg = det_cfg["stage1_ewma_pca"]
    pca_bundle = fit_normal_scaler_and_pca(
        df_normal_train,
        feature_cols=ewma_phys_cols,
        variance_threshold=float(ewma_pca_cfg["variance_threshold"]),
        alpha=float(ewma_pca_cfg["alpha"]),
    )
    cal_scale = float(ewma_pca_cfg["calibration_scale"])
    # Check empirical quantile on normal_val_internal (351..500) using 1..350 PCA fit
    pca_int = fit_normal_scaler_and_pca(
        norm_fit,
        feature_cols=ewma_phys_cols,
        variance_threshold=float(ewma_pca_cfg["variance_threshold"]),
        alpha=float(ewma_pca_cfg["alpha"]),
    )
    _, val_t2, val_q = compute_pca_statistics(norm_val[ewma_phys_cols].to_numpy(dtype=np.float64), pca_int)
    t2_limit = max(pca_bundle["t2_limit"] * cal_scale, float(np.quantile(val_t2, 0.995)))
    q_limit = max(pca_bundle["q_limit"] * cal_scale, float(np.quantile(val_q, 0.995)))

    scaler = StandardScaler()
    X_norm_fit_s = scaler.fit_transform(norm_fit[feature_cols].to_numpy(dtype=np.float64))
    X_norm_val_s = scaler.transform(norm_val[feature_cols].to_numpy(dtype=np.float64))

    if_cfg = det_cfg["isolation_forest"]
    iforest = IsolationForest(
        n_estimators=int(if_cfg["n_estimators"]),
        contamination=float(if_cfg["contamination"]),
        random_state=int(if_cfg["random_state"]),
        n_jobs=int(if_cfg["n_jobs"]),
    )
    iforest.fit(X_norm_fit_s)
    val_if_scores = -iforest.score_samples(X_norm_val_s)
    if_thresh = float(np.quantile(val_if_scores, float(det_cfg["normal_val_quantile_iforest"])))

    # Stage 2: Supervised binary XGBoost trained on normal_train_fit + supervised_train
    train_bin = pd.concat([norm_fit, df_sup_train], ignore_index=True)
    X_bin = train_bin[feature_cols].to_numpy(dtype=np.float64)
    y_bin = train_bin["y_detect"].to_numpy(dtype=np.int64)

    xgb_cfg = det_cfg["supervised_xgb"]
    xgb_bin = XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        scale_pos_weight=float(xgb_cfg["scale_pos_weight"]),
        tree_method=str(xgb_cfg["tree_method"]),
        eval_metric="logloss",
        random_state=int(xgb_cfg["random_state"]),
        n_jobs=int(xgb_cfg["n_jobs"]),
    )
    xgb_bin.fit(X_bin, y_bin)

    # Calibrate binary threshold strictly on out-of-sample normal_val_internal (351..500)
    val_probs = xgb_bin.predict_proba(norm_val[feature_cols].to_numpy(dtype=np.float64))[:, 1]
    q_sup = float(np.quantile(val_probs, float(det_cfg["normal_val_quantile_supervised"])))
    sup_thresh = max(q_sup, float(det_cfg["supervised_min_prob_floor"]))

    return {
        "scaler": scaler,
        "pca_bundle": pca_bundle,
        "ewma_phys_cols": ewma_phys_cols,
        "t2_limit": t2_limit,
        "q_limit": q_limit,
        "iforest": iforest,
        "if_thresh": if_thresh,
        "xgb_bin": xgb_bin,
        "sup_thresh": sup_thresh,
        "feature_cols": list(feature_cols),
        "val_if_scores": val_if_scores,
        "val_sup_probs": val_probs,
    }


def score_two_stage_run(
    run_df: pd.DataFrame,
    det_bundle: dict[str, Any],
    consecutive_samples: int = 3,
) -> pd.DataFrame:
    """Score a trajectory with Stage 1 (EWMA-PCA + IForest), Stage 2 (Calibrated XGB), and Two-Stage OR gate."""
    g = run_df.sort_values("sample_idx").reset_index(drop=True)
    feat_cols = det_bundle["feature_cols"]
    X = g[feat_cols].to_numpy(dtype=np.float64)
    X_s = det_bundle["scaler"].transform(X)

    ewma_cols = det_bundle["ewma_phys_cols"]
    _, t2, q_spe = compute_pca_statistics(g[ewma_cols].to_numpy(dtype=np.float64), det_bundle["pca_bundle"])
    ewma_pca_raw = (t2 > det_bundle["t2_limit"]) | (q_spe > det_bundle["q_limit"])

    if_scores = -det_bundle["iforest"].score_samples(X_s)
    if_raw = if_scores > det_bundle["if_thresh"]
    s1_raw = ewma_pca_raw | if_raw

    sup_probs = det_bundle["xgb_bin"].predict_proba(X)[:, 1]
    s2_raw = sup_probs >= det_bundle["sup_thresh"]
    two_stage_raw = s1_raw | s2_raw

    out = g[["run_id", "fault_id", "sample_idx", "time_minutes", "is_fault_active", "is_unseen_fault_holdout", "evaluation_role"]].copy()
    out["iforest_anom_score"] = if_scores
    out["sup_fault_prob"] = sup_probs
    out["alarm_stage1_iforest_confirmed"] = apply_persistence_filter(s1_raw, consecutive_samples)
    out["alarm_stage2_calib_xgb_confirmed"] = apply_persistence_filter(s2_raw, consecutive_samples)
    out["alarm_two_stage_confirmed"] = apply_persistence_filter(two_stage_raw, consecutive_samples)
    return out


def causal_smooth_probabilities(
    df_meta: pd.DataFrame,
    probs: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    """Apply trailing causal moving average to class probabilities strictly within each run_id."""
    if window <= 1:
        return probs.copy()
    smoothed = np.zeros_like(probs, dtype=np.float64)
    for _, grp in df_meta.groupby("run_id", sort=False):
        idx = grp.sort_values("sample_idx").index.to_numpy()
        p_df = pd.DataFrame(probs[idx])
        smoothed[idx] = p_df.rolling(window=window, min_periods=1).mean().to_numpy(dtype=np.float64)
    return smoothed


def compute_multiclass_brier_and_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[int],
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute multiclass Brier score and Expected Calibration Error (ECE)."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[int(y)] for y in y_true], dtype=np.int64)
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0

    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    conf = np.max(probs, axis=1)
    pred_idx = np.argmax(probs, axis=1)
    correct = (pred_idx == y_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if np.any(mask):
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(conf[mask]))
            ece += (np.sum(mask) / n) * abs(acc_b - conf_b)
    return round(brier, 5), round(float(ece), 5)


def fit_diagnosis_ensemble(
    df_fault_train: pd.DataFrame,
    feature_cols: list[str],
    unseen_fault_ids: set[int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit tuned 18-class Diagnosis Ensemble (XGBoost + ExtraTrees + RandomForest)."""
    _assert_supervised_train_rows(df_fault_train, unseen_fault_ids, "m4b_diag_ensemble", allow_normal=False)
    X = df_fault_train[feature_cols].to_numpy(dtype=np.float64)
    y_raw = df_fault_train["y_diag"].to_numpy(dtype=np.int64)

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    diag_cfg = cfg["diagnosis_ensemble"]

    x_cfg = diag_cfg["xgboost"]
    xgb = XGBClassifier(
        n_estimators=int(x_cfg["n_estimators"]),
        max_depth=int(x_cfg["max_depth"]),
        learning_rate=float(x_cfg["learning_rate"]),
        subsample=float(x_cfg["subsample"]),
        colsample_bytree=float(x_cfg["colsample_bytree"]),
        tree_method=str(x_cfg["tree_method"]),
        eval_metric="mlogloss",
        random_state=int(x_cfg["random_state"]),
        n_jobs=int(x_cfg["n_jobs"]),
    )
    xgb.fit(X, y_enc)

    et_cfg = diag_cfg["extratrees"]
    et = ExtraTreesClassifier(
        n_estimators=int(et_cfg["n_estimators"]),
        max_depth=int(et_cfg["max_depth"]),
        min_samples_leaf=int(et_cfg["min_samples_leaf"]),
        class_weight=str(et_cfg["class_weight"]),
        random_state=int(et_cfg["random_state"]),
        n_jobs=int(et_cfg["n_jobs"]),
    )
    et.fit(X, y_enc)

    rf_cfg = diag_cfg["random_forest"]
    rf = RandomForestClassifier(
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=int(rf_cfg["max_depth"]),
        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
        class_weight=str(rf_cfg["class_weight"]),
        random_state=int(rf_cfg["random_state"]),
        n_jobs=int(rf_cfg["n_jobs"]),
    )
    rf.fit(X, y_enc)

    return {
        "xgb": xgb,
        "extratrees": et,
        "rf": rf,
        "label_encoder": le,
        "feature_cols": list(feature_cols),
        "seen_classes": [int(c) for c in le.classes_],
    }


def predict_ensemble_proba(ens_bundle: dict[str, Any], df_eval: pd.DataFrame) -> np.ndarray:
    """Compute soft-voting average probability matrix across XGBoost, ExtraTrees, and RF."""
    X = df_eval[ens_bundle["feature_cols"]].to_numpy(dtype=np.float64)
    p_xgb = ens_bundle["xgb"].predict_proba(X)
    p_et = ens_bundle["extratrees"].predict_proba(X)
    p_rf = ens_bundle["rf"].predict_proba(X)
    return (0.5 * p_xgb + 0.25 * p_et + 0.25 * p_rf)


def plot_before_after_upgrade(
    m2_metrics: dict[str, Any],
    m3_metrics: dict[str, Any],
    m4b_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot M2/M3 vs M4b reliability improvements across Normal FAR, Detection, and Diagnosis."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left panel: Normal FAR (%) vs Seen-Fault Recall (%) across milestones
    labels = ["M2 PCA\n(T2 or Q)", "M3 XGB\n(Binary)", "M4 Temporal\nAE", "M4b Two-Stage\nCalibrated"]
    m2_far = m2_metrics["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_pca_combined_confirmed"]["far_pct"]
    m2_rec = m2_metrics["seen_faults_summary"]["pca_combined_confirmed"]["mean_recall_pct"]
    m3_far = m3_metrics["detection"]["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_xgb_binary_confirmed"]["far_pct"]
    m3_rec = m3_metrics["detection"]["seen_faults_summary"]["xgb_binary_confirmed"]["mean_recall_pct"]
    m4_metrics = json.loads(Path("data/interim/m4_temporal_localization_metrics.json").read_text(encoding="utf-8"))
    m4_far = m4_metrics["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_temporal_ae_confirmed"]["far_pct"]
    m4_rec = m4_metrics["seen_faults_summary"]["temporal_ae_confirmed"]["mean_recall_pct"]
    m4b_far = m4b_metrics["detection"]["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_two_stage_confirmed"]["far_pct"]
    m4b_rec = m4b_metrics["detection"]["seen_faults_summary"]["two_stage_confirmed"]["mean_recall_pct"]

    x = np.arange(len(labels))
    w = 0.34
    axes[0].bar(x - w / 2, [m2_far, m3_far, m4_far, m4b_far], width=w, label="Normal FAR % (Lower Better)", color="#d62728", alpha=0.85)
    axes[0].bar(x + w / 2, [m2_rec, m3_rec, m4_rec, m4b_rec], width=w, label="Seen-Fault Recall % (Higher Better)", color="#1f77b4", alpha=0.9)
    axes[0].axhline(2.5, color="#2ca02c", ls="--", lw=1.2, label="2.5% FAR Target")
    for xi, fval, rval in zip(x, [m2_far, m3_far, m4_far, m4b_far], [m2_rec, m3_rec, m4_rec, m4b_rec]):
        axes[0].text(xi - w / 2, fval + 1.5, f"{fval:.1f}%", ha="center", fontsize=8)
        axes[0].text(xi + w / 2, rval + 1.5, f"{rval:.1f}%", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Detection Reliability Upgrade: Normal FAR vs. Seen Recall")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Right panel: 18-class Diagnosis Macro-F1 progression
    diag_labels = ["M3 RF\n(208 feat)", "M3 XGB\n(208 feat)", f"M4b Ensemble\n({m4b_metrics['feature_count']} feat raw)", "M4b Ensemble\n(Causal Smooth W=5)"]
    diag_vals = [
        m3_metrics["diagnosis"]["test_seen"]["rf"]["macro_f1"] * 100.0,
        m3_metrics["diagnosis"]["test_seen"]["xgb"]["macro_f1"] * 100.0,
        m4b_metrics["diagnosis"]["test_seen"]["ensemble_raw"]["macro_f1"] * 100.0,
        m4b_metrics["diagnosis"]["test_seen"]["ensemble_smoothed"]["macro_f1"] * 100.0,
    ]
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]
    bars = axes[1].bar(np.arange(len(diag_labels)), diag_vals, color=colors, width=0.52)
    for b, v in zip(bars, diag_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}%", ha="center", fontsize=8.5)
    axes[1].set_xticks(np.arange(len(diag_labels)))
    axes[1].set_xticklabels(diag_labels)
    axes[1].set_ylim(60, 102)
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_title("18-Class Seen-Fault Diagnosis Macro-F1 Upgrade")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def render_m4b_report(
    metrics: dict[str, Any],
    m2_metrics: dict[str, Any],
    m3_metrics: dict[str, Any],
    per_fault_df: pd.DataFrame,
) -> str:
    """Render reports/m4b_reliability_upgrade_report.md."""
    det = metrics["detection"]
    diag = metrics["diagnosis"]
    m3_norm = m3_metrics["detection"]["untouched_test_normal_burden"]["all_untouched_normal"]
    m3_seen = m3_metrics["detection"]["seen_faults_summary"]
    m3_unseen = m3_metrics["detection"]["unseen_faults_summary"]
    m2_norm = m2_metrics["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_pca_combined_confirmed"]
    m2_seen = m2_metrics["seen_faults_summary"]["pca_combined_confirmed"]
    m2_unseen = m2_metrics["unseen_faults_summary"]["pca_combined_confirmed"]

    ts_norm = det["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_two_stage_confirmed"]
    ts_seen = det["seen_faults_summary"]["two_stage_confirmed"]
    ts_unseen = det["unseen_faults_summary"]["two_stage_confirmed"]
    s1_norm = det["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_stage1_iforest_confirmed"]
    s1_seen = det["seen_faults_summary"]["stage1_iforest_confirmed"]
    s1_unseen = det["unseen_faults_summary"]["stage1_iforest_confirmed"]
    s2_norm = det["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_stage2_calib_xgb_confirmed"]
    s2_seen = det["seen_faults_summary"]["stage2_calib_xgb_confirmed"]
    s2_unseen = det["unseen_faults_summary"]["stage2_calib_xgb_confirmed"]

    lines: list[str] = [
        "# Milestone 4b Report — Multi-Horizon EWMA & Calibrated Two-Stage Reliability Upgrade",
        "",
        f"- **Generated:** {metrics['generated_utc']}",
        f"- **Feature Space:** `{metrics['feature_count']}` strictly causal within-run features (`52` raw + `diff1` + `W=10,20` rolling mean/std + `EWMA(span=15)` + `7` TEP physical differentials)",
        f"- **Calibration Gate:** Thresholds calibrated strictly on `normal_train` (`d00` `1..350` fit -> `351..500` val): Stage-1 IForest cutoff = `{det['calibration']['iforest_threshold']:.4f}`, Stage-2 Calibrated XGB cutoff = `{det['calibration']['supervised_threshold']:.4f}`",
        "",
        "## 1. Before-vs-After Detection Reliability (`c = 3` Persistence, `4,320` Normal Test Steps)",
        "",
        "| System | Normal FAR (%) | Events/100h | Seen Recall (%) | Seen Delay (min) | Unseen (`1,8,13`) Recall (%) | Unseen Delay (min) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| M2 PCA ($T^2 \\lor Q$) | {m2_norm['far_pct']:.2f}% | {m2_norm['events_per_100h']:.2f} | {m2_seen['mean_recall_pct']:.2f}% | {m2_seen['mean_delay_minutes_detected']:.1f} | {m2_unseen['mean_recall_pct']:.2f}% | {m2_unseen['mean_delay_minutes_detected']:.1f} |",
        f"| M3 XGBoost Binary (uncalibrated) | {m3_norm['alarm_xgb_binary_confirmed']['far_pct']:.2f}% | {m3_norm['alarm_xgb_binary_confirmed']['events_per_100h']:.2f} | {m3_seen['xgb_binary_confirmed']['mean_recall_pct']:.2f}% | {m3_seen['xgb_binary_confirmed']['mean_delay_minutes_detected']:.1f} | {m3_unseen['xgb_binary_confirmed']['mean_recall_pct']:.2f}% | {m3_unseen['xgb_binary_confirmed']['mean_delay_minutes_detected']:.1f} |",
        f"| M4b Stage 1 (EWMA-PCA + IForest) | {s1_norm['far_pct']:.2f}% | {s1_norm['events_per_100h']:.2f} | {s1_seen['mean_recall_pct']:.2f}% | {s1_seen['mean_delay_minutes_detected']:.1f} | {s1_unseen['mean_recall_pct']:.2f}% | {s1_unseen['mean_delay_minutes_detected']:.1f} |",
        f"| M4b Stage 2 (Calibrated XGB) | {s2_norm['far_pct']:.2f}% | {s2_norm['events_per_100h']:.2f} | {s2_seen['mean_recall_pct']:.2f}% | {s2_seen['mean_delay_minutes_detected']:.1f} | {s2_unseen['mean_recall_pct']:.2f}% | {s2_unseen['mean_delay_minutes_detected']:.1f} |",
        f"| **M4b Two-Stage Hybrid Gate** | **{ts_norm['far_pct']:.2f}%** | **{ts_norm['events_per_100h']:.2f}** | **{ts_seen['mean_recall_pct']:.2f}%** | **{ts_seen['mean_delay_minutes_detected']:.1f}** | **{ts_unseen['mean_recall_pct']:.2f}%** | **{ts_unseen['mean_delay_minutes_detected']:.1f}** |",
        "",
        "## 2. Hard-Fault (`IDV 3, 9, 15`) & Unseen-Fault (`IDV 1, 8, 13`) Spotlight (Two-Stage Gate)",
        "",
        "| Fault ID | Unseen Holdout | Two-Stage Recall (%) | Two-Stage Delay (steps / min) |",
        "|---:|:---:|---:|---|",
    ]
    sub_ts = per_fault_df[per_fault_df["detector"] == "two_stage_confirmed"].set_index("fault_id")
    for fid in [1, 8, 13, 3, 9, 15]:
        r = sub_ts.loc[fid]
        dstr = f"{int(r['delay_samples'])} / {r['delay_minutes']:.1f} min" if pd.notna(r["delay_samples"]) else "Undetected"
        lines.append(f"| `IDV {fid}` | {'Yes' if fid in {1, 8, 13} else 'No'} | {100.0 * r['recall']:.2f}% | {dstr} |")

    lines.extend(
        [
            "",
            "## 3. 18-Class Diagnosis Ensemble & Calibration Upgrade (`14,400` Test Steps)",
            "",
            f"- **Internal Chronological Blocked Val (`1..360` $\\rightarrow$ `381..480`):** Ensemble Raw Macro-F1 = `{diag['internal_blocked_val']['raw_macro_f1']:.4f}`, Smoothed (`W=5`) Macro-F1 = `{diag['internal_blocked_val']['smoothed_macro_f1']:.4f}`",
            "",
            "| Model | Macro-F1 | Balanced Accuracy | Multiclass Brier Score | ECE (10-bin) |",
            "|---|---:|---:|---:|---:|",
            f"| M3 XGBoost (208 feat, step-level) | {m3_metrics['diagnosis']['test_seen']['xgb']['macro_f1']:.4f} | {m3_metrics['diagnosis']['test_seen']['xgb']['balanced_accuracy']:.4f} | — | — |",
            f"| M4b Ensemble ({metrics['feature_count']} feat, raw step) | {diag['test_seen']['ensemble_raw']['macro_f1']:.4f} | {diag['test_seen']['ensemble_raw']['balanced_accuracy']:.4f} | {diag['test_seen']['ensemble_raw']['brier_score']:.5f} | {diag['test_seen']['ensemble_raw']['ece']:.5f} |",
            f"| **M4b Ensemble (`W=5` causal smooth)** | **{diag['test_seen']['ensemble_smoothed']['macro_f1']:.4f}** | **{diag['test_seen']['ensemble_smoothed']['balanced_accuracy']:.4f}** | **{diag['test_seen']['ensemble_smoothed']['brier_score']:.5f}** | **{diag['test_seen']['ensemble_smoothed']['ece']:.5f}** |",
            f"| **M4b Run-Level Mean-Prob Diagnosis (`18` runs)** | **{diag['test_seen']['run_level']['macro_f1']:.4f}** | **{diag['test_seen']['run_level']['balanced_accuracy']:.4f}** | — | — |",
            "",
            "## 4. Diagnostic Figure",
            "",
            "- [m4b_before_after_comparison.png](figures/m4b_before_after_comparison.png)",
        ]
    )
    return "\n".join(lines) + "\n"


def run_m4b_pipeline(config_path: Path) -> dict[str, Any]:
    """Execute Milestone 4b multi-horizon EWMA feature engineering, two-stage calibration, and diagnosis."""
    cfg = load_m4b_config(config_path)
    inp = cfg["input"]
    feat_cfg = cfg["features"]
    out = cfg["outputs"]
    unseen_set = {int(x) for x in inp["unseen_fault_holdout_ids"]}
    sampling_min = float(inp["sampling_minutes"])
    onset_sample = int(inp["test_fault_onset_sample_1based"])
    c_persist = int(cfg["detection_two_stage"]["consecutive_samples"])

    traj_raw = pd.read_parquet(inp["trajectories_parquet"])
    traj_m4b, feat_cols = engineer_m4b_features(
        traj_raw,
        base_cols=FEATURE_COLUMNS,
        rolling_windows=[int(w) for w in feat_cfg["rolling_windows"]],
        ewma_span=int(feat_cfg["ewma_span"]),
        include_diff1=bool(feat_cfg["include_diff1"]),
        include_physical_differentials=bool(feat_cfg["include_physical_differentials"]),
    )

    normal_train_df = traj_m4b[traj_m4b["evaluation_role"] == "normal_train"].sort_values("sample_idx")
    sup_train_df = traj_m4b[traj_m4b["evaluation_role"] == "supervised_train"].copy()
    test_df = traj_m4b[traj_m4b["split_origin"] == "test_file"].copy()

    # 1. Fit & calibrate Two-Stage Detection Gate strictly on d00 + supervised_train
    det_bundle = fit_calibrated_two_stage_detector(normal_train_df, sup_train_df, feat_cols, unseen_set, cfg)

    scored_by_run: dict[str, pd.DataFrame] = {}
    for run_id, grp in test_df.groupby("run_id", sort=True):
        scored_by_run[str(run_id)] = score_two_stage_run(grp, det_bundle, consecutive_samples=c_persist)

    det_alarm_cols = [
        "alarm_stage1_iforest_confirmed",
        "alarm_stage2_calib_xgb_confirmed",
        "alarm_two_stage_confirmed",
    ]
    d00_te_sc = scored_by_run["test_f00"]
    prefault_segs = [sc[sc["sample_idx"] < onset_sample] for rid, sc in scored_by_run.items() if rid != "test_f00"]
    det_normal_burden = {
        "d00_te_only": _evaluate_normal_burden([d00_te_sc], det_alarm_cols, sampling_min),
        "all_untouched_normal": _evaluate_normal_burden([d00_te_sc] + prefault_segs, det_alarm_cols, sampling_min),
    }

    det_map = {
        "stage1_iforest_confirmed": "alarm_stage1_iforest_confirmed",
        "stage2_calib_xgb_confirmed": "alarm_stage2_calib_xgb_confirmed",
        "two_stage_confirmed": "alarm_two_stage_confirmed",
    }
    per_fault_rows: list[dict[str, Any]] = []
    for fid in range(1, 22):
        rid = f"test_f{fid:02d}"
        sc = scored_by_run[rid]
        is_unseen = bool(sc["is_unseen_fault_holdout"].iloc[0])
        for det_name, acol in det_map.items():
            res = compute_run_detection_delay(sc, acol, onset_sample_1based=onset_sample, sampling_minutes=sampling_min)
            per_fault_rows.append({"run_id": rid, "fault_id": fid, "is_unseen_fault_holdout": is_unseen, "detector": det_name, **res})
    per_fault_df = pd.DataFrame(per_fault_rows)

    det_keys = list(det_map.keys())
    det_seen = _aggregate_fault_group(per_fault_df[~per_fault_df["is_unseen_fault_holdout"]], det_keys)
    det_unseen = _aggregate_fault_group(per_fault_df[per_fault_df["is_unseen_fault_holdout"]], det_keys)

    # 2. Diagnosis Ensemble + Causal Probability Smoothing
    d_cfg = cfg["diagnosis_ensemble"]
    tr_end = int(d_cfg["internal_blocked_train_end"])
    va_start = int(d_cfg["internal_blocked_val_start"])
    w_smooth = int(d_cfg["causal_prob_smooth_window"])
    n_bins = int(d_cfg["n_ece_bins"])

    int_tr = sup_train_df[sup_train_df["sample_idx"] <= tr_end].reset_index(drop=True)
    int_va = sup_train_df[sup_train_df["sample_idx"] >= va_start].reset_index(drop=True)
    int_ens = fit_diagnosis_ensemble(int_tr, feat_cols, unseen_set, cfg)
    seen_classes = int_ens["seen_classes"]
    le = int_ens["label_encoder"]

    int_probs_raw = predict_ensemble_proba(int_ens, int_va)
    int_probs_sm = causal_smooth_probabilities(int_va, int_probs_raw, window=w_smooth)
    y_int_true = int_va["y_diag"].to_numpy(dtype=np.int64)
    y_int_raw = le.inverse_transform(np.argmax(int_probs_raw, axis=1))
    y_int_sm = le.inverse_transform(np.argmax(int_probs_sm, axis=1))

    # Final ensemble fit on all 18 supervised_train runs (8,640 rows)
    ens_bundle = fit_diagnosis_ensemble(sup_train_df, feat_cols, unseen_set, cfg)
    test_seen_active = (
        test_df[(test_df["evaluation_role"] == "untouched_test_seen_fault") & (test_df["is_fault_active"] == 1)]
        .sort_values(["run_id", "sample_idx"])
        .reset_index(drop=True)
    )
    probs_raw = predict_ensemble_proba(ens_bundle, test_seen_active)
    probs_sm = causal_smooth_probabilities(test_seen_active, probs_raw, window=w_smooth)
    y_true = test_seen_active["y_diag"].to_numpy(dtype=np.int64)
    y_pred_raw = ens_bundle["label_encoder"].inverse_transform(np.argmax(probs_raw, axis=1))
    y_pred_sm = ens_bundle["label_encoder"].inverse_transform(np.argmax(probs_sm, axis=1))

    brier_raw, ece_raw = compute_multiclass_brier_and_ece(y_true, probs_raw, seen_classes, n_bins=n_bins)
    brier_sm, ece_sm = compute_multiclass_brier_and_ece(y_true, probs_sm, seen_classes, n_bins=n_bins)

    # Run-level diagnosis via mean predicted probabilities per run
    run_true, run_pred = [], []
    probs_df = pd.DataFrame(probs_sm, index=test_seen_active.index)
    for rid, grp in test_seen_active.groupby("run_id", sort=True):
        mean_p = probs_df.loc[grp.index].mean(axis=0).to_numpy()
        run_true.append(int(grp["y_diag"].iloc[0]))
        run_pred.append(int(ens_bundle["label_encoder"].inverse_transform([int(np.argmax(mean_p))])[0]))

    metrics = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "feature_count": len(feat_cols),
        "consecutive_samples": c_persist,
        "detection": {
            "calibration": {
                "iforest_threshold": round(det_bundle["if_thresh"], 6),
                "supervised_threshold": round(det_bundle["sup_thresh"], 6),
            },
            "untouched_test_normal_burden": det_normal_burden,
            "seen_faults_summary": det_seen,
            "unseen_faults_summary": det_unseen,
        },
        "diagnosis": {
            "n_seen_classes": len(seen_classes),
            "causal_prob_smooth_window": w_smooth,
            "internal_blocked_val": {
                "raw_macro_f1": round(float(f1_score(y_int_true, y_int_raw, labels=seen_classes, average="macro")), 4),
                "smoothed_macro_f1": round(float(f1_score(y_int_true, y_int_sm, labels=seen_classes, average="macro")), 4),
            },
            "test_seen": {
                "ensemble_raw": {
                    "macro_f1": round(float(f1_score(y_true, y_pred_raw, labels=seen_classes, average="macro")), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred_raw)), 4),
                    "brier_score": brier_raw,
                    "ece": ece_raw,
                },
                "ensemble_smoothed": {
                    "macro_f1": round(float(f1_score(y_true, y_pred_sm, labels=seen_classes, average="macro")), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred_sm)), 4),
                    "brier_score": brier_sm,
                    "ece": ece_sm,
                },
                "run_level": {
                    "runs_correct": int(sum(t == p for t, p in zip(run_true, run_pred))),
                    "total_runs": len(run_true),
                    "macro_f1": round(float(f1_score(run_true, run_pred, labels=seen_classes, average="macro")), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(run_true, run_pred)), 4),
                },
            },
        },
    }

    models_dir = Path(out["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(det_bundle, models_dir / "two_stage_detector.joblib")
    joblib.dump(ens_bundle, models_dir / "diagnosis_ensemble.joblib")

    metrics_path = Path(out["metrics_json"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    per_fault_path = Path(out["per_fault_parquet"])
    per_fault_path.parent.mkdir(parents=True, exist_ok=True)
    per_fault_df.to_parquet(per_fault_path, index=False)

    m2_metrics = json.loads(Path(inp["m2_metrics_json"]).read_text(encoding="utf-8"))
    m3_metrics = json.loads(Path(inp["m3_metrics_json"]).read_text(encoding="utf-8"))
    plot_before_after_upgrade(m2_metrics, m3_metrics, metrics, Path(out["fig_before_after"]))

    report_path = Path(out["report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_m4b_report(metrics, m2_metrics, m3_metrics, per_fault_df), encoding="utf-8")

    return {
        "metrics": metrics,
        "per_fault_df": per_fault_df,
        "metrics_path": str(metrics_path),
        "per_fault_path": str(per_fault_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 4b Reliability Upgrade.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m4b_reliability_upgrade.yaml"),
        help="Path to M4b YAML configuration.",
    )
    args = parser.parse_args()
    res = run_m4b_pipeline(args.config)
    m = res["metrics"]
    print(f"M4b engineered {m['feature_count']} strictly causal multi-horizon/EWMA/physical features")
    for k, r in m["detection"]["untouched_test_normal_burden"]["all_untouched_normal"].items():
        print(f"  Normal FAR {k}: {r['far_pct']:.2f}% ({r['alarm_events']} events, {r['events_per_100h']:.2f}/100h)")
    print("Seen Faults (18):", json.dumps(m["detection"]["seen_faults_summary"]))
    print("Unseen Faults (1,8,13):", json.dumps(m["detection"]["unseen_faults_summary"]))
    print("Diagnosis Upgrade:", json.dumps(m["diagnosis"]["test_seen"]))
    print(f"Wrote: {res['metrics_path']}, {res['per_fault_path']}, {res['report_path']}")


if __name__ == "__main__":
    main()
