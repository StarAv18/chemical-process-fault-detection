"""Milestone 5b: Calibrated Multi-Paradigm Stacking Detector & Cost-Sensitive Diagnosis Ensemble.

Upgrades M4b without touching IDV [1, 8, 13] or *_te test runs during training/calibration:
1. Task A — Multi-Paradigm Detection Ensemble:
   Combines normalized excess anomaly scores across EWMA-PCA, Isolation Forest,
   Temporal Autoencoder (Q_AE), and Supervised XGBoost logits, calibrated strictly on
   normal_train (d00 351..500, c = 3 persistence) targeting <= 1.5% normal FAR (< 10/100h)
   while improving recall and delay across seen, unseen (1,8,13), and hard faults (3,9,15).
2. Task B — Calibrated & Cost-Sensitive 18-Class Diagnosis Ensemble:
   Trains weighted XGBoost + ExtraTrees + RandomForest with class-weight boosts for
   confused clusters {3, 9, 15} and {10, 16}, out-of-fold Temperature Scaling strictly on
   chronological blocked CV inside supervised_train, causal trailing smoothing (W = 8),
   and an Open-Set Selective Prediction curve (IDV [1, 8, 13] rejection vs seen coverage).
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
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score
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
from src.m4_temporal_and_localization import fit_temporal_autoencoder, score_run_with_temporal_ae
from src.m4b_reliability_upgrade import (
    PHYSICAL_DIFF_NAMES,
    causal_smooth_probabilities,
    compute_multiclass_brier_and_ece,
    engineer_m4b_features,
)


def load_m5b_config(config_path: Path) -> dict[str, Any]:
    """Load Milestone 5b YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _logit(probs: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Transform probabilities cleanly to bounded log-odds."""
    p = np.clip(probs, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling T > 0 to multiclass probability matrix."""
    t = max(float(temperature), 1e-3)
    log_p = np.log(np.clip(probs, 1e-12, 1.0)) / t
    log_p -= np.max(log_p, axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / np.sum(exp_p, axis=1, keepdims=True)


def fit_temperature_scaler(oof_probs: np.ndarray, y_true_enc: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing multiclass log-loss on OOF probabilities."""
    n_classes = oof_probs.shape[1]
    labels = np.arange(n_classes)

    def _obj(temp: float) -> float:
        scaled = apply_temperature_scaling(oof_probs, temp)
        return float(log_loss(y_true_enc, scaled, labels=labels))

    res = minimize_scalar(_obj, bounds=(0.15, 5.0), method="bounded")
    return round(float(res.x), 5)


def build_cluster_class_weights(
    seen_classes: list[int],
    cluster_weights_cfg: dict[str, Any],
) -> dict[int, float]:
    """Build per-class weight map boosting confused TEP fault clusters {3,9,15} and {10,16}."""
    w_3_9_15 = float(cluster_weights_cfg.get("cluster_3_9_15", 2.0))
    w_10_16 = float(cluster_weights_cfg.get("cluster_10_16", 1.5))
    weights: dict[int, float] = {}
    for cls in seen_classes:
        c = int(cls)
        if c in {3, 9, 15}:
            weights[c] = w_3_9_15
        elif c in {10, 16}:
            weights[c] = w_10_16
        else:
            weights[c] = 1.0
    return weights


def _normalize_component(
    values: np.ndarray,
    median_ref: float,
    upper_ref: float,
    clip_upper: float,
) -> np.ndarray:
    """Scale detector score strictly relative to normal_val median and upper quantile."""
    denom = max(float(upper_ref) - float(median_ref), 1e-6)
    z = (values - float(median_ref)) / denom
    return np.clip(z, 0.0, float(clip_upper))


def fit_multi_paradigm_detector(
    df_normal_train: pd.DataFrame,
    df_sup_train: pd.DataFrame,
    feature_cols: list[str],
    unseen_fault_ids: set[int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit EWMA-PCA, IsolationForest, Temporal AE, and Binary XGB strictly on normal_train + sup_train."""
    _assert_normal_only_rows(df_normal_train, "m5b_det_normal")
    _assert_supervised_train_rows(df_sup_train, unseen_fault_ids, "m5b_det_sup", allow_normal=False)

    det_cfg = cfg["detection_stack"]
    ewma_span = int(cfg["features"]["ewma_span"])
    norm_sorted = df_normal_train.sort_values("sample_idx").copy()
    norm_fit = norm_sorted[norm_sorted["sub_segment_role"] == "normal_train_fit"].sort_values("sample_idx")
    norm_val = norm_sorted[norm_sorted["sub_segment_role"] == "normal_val_internal"].sort_values("sample_idx")

    # 1. EWMA-PCA fit on norm_fit (d00 1..350) -> limits checked on norm_val (d00 351..500)
    ewma_phys_cols = [f"{c}_ewma{ewma_span}" for c in FEATURE_COLUMNS] + PHYSICAL_DIFF_NAMES
    ep_cfg = det_cfg["ewma_pca"]
    pca_fit = fit_normal_scaler_and_pca(
        norm_fit,
        feature_cols=ewma_phys_cols,
        variance_threshold=float(ep_cfg["variance_threshold"]),
        alpha=float(ep_cfg["alpha"]),
    )
    _, val_t2, val_q = compute_pca_statistics(norm_val[ewma_phys_cols].to_numpy(dtype=np.float64), pca_fit)
    cal_scale = float(ep_cfg["calibration_scale"])
    pca_bundle = fit_normal_scaler_and_pca(
        norm_sorted,
        feature_cols=ewma_phys_cols,
        variance_threshold=float(ep_cfg["variance_threshold"]),
        alpha=float(ep_cfg["alpha"]),
    )
    t2_limit = max(pca_bundle["t2_limit"] * cal_scale, float(np.quantile(val_t2, 0.995)))
    q_limit = max(pca_bundle["q_limit"] * cal_scale, float(np.quantile(val_q, 0.995)))
    val_ewma_ratio = np.maximum(val_t2 / t2_limit, val_q / q_limit)

    # 2. Isolation Forest fit on norm_fit -> scored on norm_val
    scaler = StandardScaler()
    X_fit_s = scaler.fit_transform(norm_fit[feature_cols].to_numpy(dtype=np.float64))
    X_val_s = scaler.transform(norm_val[feature_cols].to_numpy(dtype=np.float64))
    if_cfg = det_cfg["isolation_forest"]
    iforest = IsolationForest(
        n_estimators=int(if_cfg["n_estimators"]),
        contamination=float(if_cfg["contamination"]),
        random_state=int(if_cfg["random_state"]),
        n_jobs=int(if_cfg["n_jobs"]),
    )
    iforest.fit(X_fit_s)
    val_if_scores = -iforest.score_samples(X_val_s)

    # 3. Temporal Autoencoder (W=20, 52 base vars) fit strictly on norm_fit -> norm_val
    ae_bundle = fit_temporal_autoencoder(
        norm_sorted,
        feature_cols=FEATURE_COLUMNS,
        cfg={"temporal_autoencoder": det_cfg["temporal_ae"]},
    )
    ae_norm_scored, _ = score_run_with_temporal_ae(
        norm_sorted,
        ae_bundle,
        consecutive_samples=int(det_cfg["consecutive_samples"]),
    )
    val_mask_idx = norm_sorted["sub_segment_role"].to_numpy() == "normal_val_internal"
    val_ae_scores = ae_norm_scored.loc[val_mask_idx, "q_ae_score"].to_numpy(dtype=np.float64)

    # 4. Supervised Binary XGBoost fit on norm_fit + df_sup_train -> logits on norm_val
    train_bin = pd.concat([norm_fit, df_sup_train], ignore_index=True)
    X_bin = train_bin[feature_cols].to_numpy(dtype=np.float64)
    y_bin = train_bin["y_detect"].to_numpy(dtype=np.int64)
    x_cfg = det_cfg["supervised_xgb"]
    xgb_bin = XGBClassifier(
        n_estimators=int(x_cfg["n_estimators"]),
        max_depth=int(x_cfg["max_depth"]),
        learning_rate=float(x_cfg["learning_rate"]),
        subsample=float(x_cfg["subsample"]),
        colsample_bytree=float(x_cfg["colsample_bytree"]),
        reg_lambda=float(x_cfg["reg_lambda"]),
        scale_pos_weight=float(x_cfg["scale_pos_weight"]),
        tree_method=str(x_cfg["tree_method"]),
        eval_metric="logloss",
        random_state=int(x_cfg["random_state"]),
        n_jobs=int(x_cfg["n_jobs"]),
    )
    xgb_bin.fit(X_bin, y_bin)
    val_xgb_probs = xgb_bin.predict_proba(norm_val[feature_cols].to_numpy(dtype=np.float64))[:, 1]
    val_xgb_logits = _logit(val_xgb_probs)

    # Calibrate normalization stats strictly from out-of-sample normal_val_internal (d00 351..500)
    q_ref = float(det_cfg["component_ref_quantile"])
    clip_u = float(det_cfg["component_clip_upper"])
    weights = {k: float(v) for k, v in det_cfg["paradigm_weights"].items()}

    raw_val_map = {
        "ewma_pca": val_ewma_ratio,
        "iforest": val_if_scores,
        "temporal_ae": val_ae_scores,
        "calib_xgb": val_xgb_logits,
    }
    norm_params: dict[str, dict[str, float]] = {}
    val_stack_score = np.zeros(len(norm_val), dtype=np.float64)
    for k, arr in raw_val_map.items():
        med = float(np.median(arr))
        upper = max(float(np.quantile(arr, q_ref)), med + 1e-6)
        norm_params[k] = {"median": med, "upper": upper}
        val_stack_score += weights[k] * _normalize_component(arr, med, upper, clip_u)

    q_ens = float(det_cfg["normal_val_ensemble_quantile"])
    guard = float(det_cfg["ensemble_guard_band"])
    stack_thresh = float(np.quantile(val_stack_score, q_ens)) * guard

    return {
        "scaler": scaler,
        "pca_bundle": pca_bundle,
        "ewma_phys_cols": ewma_phys_cols,
        "t2_limit": float(t2_limit),
        "q_limit": float(q_limit),
        "iforest": iforest,
        "if_thresh": float(np.max(val_if_scores)),
        "ae_bundle": ae_bundle,
        "xgb_bin": xgb_bin,
        "xgb_prob_thresh": max(float(np.max(val_xgb_probs)), 0.995),
        "feature_cols": list(feature_cols),
        "norm_params": norm_params,
        "weights": weights,
        "clip_upper": clip_u,
        "stack_thresh": float(stack_thresh),
        "val_stack_max": float(np.max(val_stack_score)),
        "guard_band": guard,
    }


def score_multi_paradigm_run(
    run_df: pd.DataFrame,
    det_bundle: dict[str, Any],
    consecutive_samples: int = 3,
) -> pd.DataFrame:
    """Score a trajectory with EWMA-PCA, IForest, Temporal AE, Calibrated XGB, and M5b Stack."""
    g = run_df.sort_values("sample_idx").reset_index(drop=True)
    feat_cols = det_bundle["feature_cols"]
    X = g[feat_cols].to_numpy(dtype=np.float64)
    X_s = det_bundle["scaler"].transform(X)

    # Component raw scores
    ewma_cols = det_bundle["ewma_phys_cols"]
    _, t2, q_spe = compute_pca_statistics(g[ewma_cols].to_numpy(dtype=np.float64), det_bundle["pca_bundle"])
    ewma_ratio = np.maximum(t2 / det_bundle["t2_limit"], q_spe / det_bundle["q_limit"])

    if_scores = -det_bundle["iforest"].score_samples(X_s)
    ae_scored, _ = score_run_with_temporal_ae(g, det_bundle["ae_bundle"], consecutive_samples=consecutive_samples)
    ae_scores = ae_scored["q_ae_score"].to_numpy(dtype=np.float64)

    xgb_probs = det_bundle["xgb_bin"].predict_proba(X)[:, 1]
    xgb_logits = _logit(xgb_probs)

    raw_map = {
        "ewma_pca": ewma_ratio,
        "iforest": if_scores,
        "temporal_ae": ae_scores,
        "calib_xgb": xgb_logits,
    }
    np_cfg = det_bundle["norm_params"]
    weights = det_bundle["weights"]
    clip_u = det_bundle["clip_upper"]

    stack_score = np.zeros(len(g), dtype=np.float64)
    for k, arr in raw_map.items():
        comp = _normalize_component(arr, np_cfg[k]["median"], np_cfg[k]["upper"], clip_u)
        stack_score += weights[k] * comp

    ewma_raw = ewma_ratio > 1.0
    if_raw = if_scores > det_bundle["if_thresh"]
    ae_raw = ae_scores > det_bundle["ae_bundle"]["q_ae_limit"]
    xgb_raw = xgb_probs >= det_bundle["xgb_prob_thresh"]
    stack_raw = stack_score >= det_bundle["stack_thresh"]

    out = g[
        ["run_id", "fault_id", "sample_idx", "time_minutes", "is_fault_active", "is_unseen_fault_holdout", "evaluation_role"]
    ].copy()
    out["m5b_stack_score"] = stack_score
    out["alarm_ewma_pca_confirmed"] = apply_persistence_filter(ewma_raw, consecutive_samples)
    out["alarm_iforest_confirmed"] = apply_persistence_filter(if_raw, consecutive_samples)
    out["alarm_temporal_ae_confirmed"] = apply_persistence_filter(ae_raw, consecutive_samples)
    out["alarm_calib_xgb_confirmed"] = apply_persistence_filter(xgb_raw, consecutive_samples)
    out["alarm_m5b_stack_confirmed"] = apply_persistence_filter(stack_raw, consecutive_samples)
    return out


def _fit_raw_diagnosis_models(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    le: LabelEncoder,
    class_weight_map: dict[int, float],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit XGBoost, ExtraTrees, and RandomForest base classifiers with cluster class weights."""
    diag_cfg = cfg["diagnosis_ensemble"]
    X = df_train[feature_cols].to_numpy(dtype=np.float32)
    y_raw = df_train["y_diag"].to_numpy(dtype=np.int64)
    y_enc = le.transform(y_raw)

    sample_weights = np.array([class_weight_map[int(c)] for c in y_raw], dtype=np.float64)
    enc_class_weight = {int(le.transform([c])[0]): float(w) for c, w in class_weight_map.items()}

    x_cfg = diag_cfg["xgboost"]
    xgb = XGBClassifier(
        n_estimators=int(x_cfg["n_estimators"]),
        max_depth=int(x_cfg["max_depth"]),
        learning_rate=float(x_cfg["learning_rate"]),
        subsample=float(x_cfg["subsample"]),
        colsample_bytree=float(x_cfg["colsample_bytree"]),
        colsample_bynode=float(x_cfg.get("colsample_bynode", 1.0)),
        max_bin=int(x_cfg.get("max_bin", 256)),
        reg_lambda=float(x_cfg["reg_lambda"]),
        tree_method=str(x_cfg["tree_method"]),
        eval_metric="mlogloss",
        random_state=int(x_cfg["random_state"]),
        n_jobs=int(x_cfg["n_jobs"]),
    )
    xgb.fit(X, y_enc, sample_weight=sample_weights)

    et_cfg = diag_cfg["extratrees"]
    et = ExtraTreesClassifier(
        n_estimators=int(et_cfg["n_estimators"]),
        max_depth=int(et_cfg["max_depth"]),
        min_samples_leaf=int(et_cfg["min_samples_leaf"]),
        class_weight=enc_class_weight,
        random_state=int(et_cfg["random_state"]),
        n_jobs=int(et_cfg["n_jobs"]),
    )
    et.fit(X, y_enc)

    rf_cfg = diag_cfg["random_forest"]
    rf = RandomForestClassifier(
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=int(rf_cfg["max_depth"]),
        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
        class_weight=enc_class_weight,
        random_state=int(rf_cfg["random_state"]),
        n_jobs=int(rf_cfg["n_jobs"]),
    )
    rf.fit(X, y_enc)

    sv_w = diag_cfg["soft_vote_weights"]
    return {
        "xgb": xgb,
        "extratrees": et,
        "rf": rf,
        "soft_vote_weights": {
            "xgboost": float(sv_w["xgboost"]),
            "extratrees": float(sv_w["extratrees"]),
            "random_forest": float(sv_w["random_forest"]),
        },
        "label_encoder": le,
        "feature_cols": list(feature_cols),
    }


def _predict_uncalibrated_ensemble_proba(raw_bundle: dict[str, Any], df_eval: pd.DataFrame) -> np.ndarray:
    """Compute weighted soft-voting probability matrix from base diagnosis classifiers."""
    X = df_eval[raw_bundle["feature_cols"]].to_numpy(dtype=np.float32)
    w = raw_bundle["soft_vote_weights"]
    return (
        w["xgboost"] * raw_bundle["xgb"].predict_proba(X)
        + w["extratrees"] * raw_bundle["extratrees"].predict_proba(X)
        + w["random_forest"] * raw_bundle["rf"].predict_proba(X)
    )


def fit_calibrated_diagnosis_ensemble(
    df_fault_train: pd.DataFrame,
    feature_cols: list[str],
    unseen_fault_ids: set[int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit cluster-reweighted 18-class ensemble + OOF temperature scaler strictly on supervised_train."""
    _assert_supervised_train_rows(df_fault_train, unseen_fault_ids, "m5b_diag_fit", allow_normal=False)
    diag_cfg = cfg["diagnosis_ensemble"]

    df_sorted = df_fault_train.sort_values(["run_id", "sample_idx"]).reset_index(drop=True)
    le = LabelEncoder()
    le.fit(df_sorted["y_diag"].to_numpy(dtype=np.int64))
    seen_classes = [int(c) for c in le.classes_]
    class_weight_map = build_cluster_class_weights(seen_classes, diag_cfg["confused_cluster_weights"])

    # Chronological K-fold blocked OOF probability calibration strictly inside supervised_train
    n_folds = int(diag_cfg["oof_num_folds"])
    gap = int(diag_cfg["oof_boundary_gap"])
    max_sample = int(df_sorted["sample_idx"].max())
    min_sample = int(df_sorted["sample_idx"].min())
    edges = np.linspace(min_sample, max_sample + 1, n_folds + 1, dtype=int)

    oof_probs_parts: list[np.ndarray] = []
    oof_y_parts: list[np.ndarray] = []
    oof_meta_parts: list[pd.DataFrame] = []

    samples_arr = df_sorted["sample_idx"].to_numpy(dtype=np.int64)
    for k in range(n_folds):
        lo, hi = int(edges[k]), int(edges[k + 1] - 1)
        val_mask = (samples_arr >= lo) & (samples_arr <= hi)
        tr_mask = (samples_arr < (lo - gap)) | (samples_arr > (hi + gap))
        df_fold_tr = df_sorted[tr_mask].reset_index(drop=True)
        df_fold_va = df_sorted[val_mask].reset_index(drop=True)
        if df_fold_tr.empty or df_fold_va.empty:
            continue
        fold_models = _fit_raw_diagnosis_models(df_fold_tr, feature_cols, le, class_weight_map, cfg)
        fold_probs = _predict_uncalibrated_ensemble_proba(fold_models, df_fold_va)
        oof_probs_parts.append(fold_probs)
        oof_y_parts.append(le.transform(df_fold_va["y_diag"].to_numpy(dtype=np.int64)))
        oof_meta_parts.append(df_fold_va[["run_id", "sample_idx", "y_diag"]].copy())
        print(f"[M5b] OOF fold {k + 1}/{n_folds} complete ({len(df_fold_va)} val rows)", flush=True)

    oof_probs = np.vstack(oof_probs_parts)
    oof_y_enc = np.concatenate(oof_y_parts)
    oof_meta = pd.concat(oof_meta_parts, axis=0).reset_index(drop=True)

    # Fit Temperature Scaling strictly on OOF probabilities
    temperature = fit_temperature_scaler(oof_probs, oof_y_enc)
    oof_probs_cal = apply_temperature_scaling(oof_probs, temperature)
    oof_probs_cal_sm = causal_smooth_probabilities(
        oof_meta,
        oof_probs_cal,
        window=int(diag_cfg["causal_prob_smooth_window"]),
    )
    oof_conf_sm = np.max(oof_probs_cal_sm, axis=1)
    cov_target = float(diag_cfg["oof_coverage_target_for_tau"])
    tau_oof_90cov = float(np.quantile(oof_conf_sm, 1.0 - cov_target))

    # Fit final ensemble on all 18 supervised_train runs
    final_models = _fit_raw_diagnosis_models(df_sorted, feature_cols, le, class_weight_map, cfg)

    return {
        **final_models,
        "seen_classes": seen_classes,
        "class_weight_map": class_weight_map,
        "temperature": temperature,
        "tau_oof_90cov": round(tau_oof_90cov, 5),
        "oof_y_true": le.inverse_transform(oof_y_enc),
        "oof_probs_raw": oof_probs,
        "oof_probs_cal": oof_probs_cal,
    }


def predict_calibrated_diagnosis_proba(ens_bundle: dict[str, Any], df_eval: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predict both uncalibrated and temperature-scaled ensemble class probabilities."""
    probs_raw = _predict_uncalibrated_ensemble_proba(ens_bundle, df_eval)
    probs_cal = apply_temperature_scaling(probs_raw, ens_bundle["temperature"])
    return probs_raw, probs_cal


def compute_selective_prediction_curve(
    y_seen_true: np.ndarray,
    probs_seen: np.ndarray,
    probs_unseen: np.ndarray,
    seen_classes: list[int],
    label_encoder: LabelEncoder,
    thresholds: list[float],
) -> dict[str, Any]:
    """Compute Open-Set Selective Prediction curve (seen coverage/accuracy vs IDV 1,8,13 rejection)."""
    conf_seen = np.max(probs_seen, axis=1)
    conf_unseen = np.max(probs_unseen, axis=1)
    pred_seen = label_encoder.inverse_transform(np.argmax(probs_seen, axis=1))

    # Binary open-set AUROC: known seen (0) vs unknown unseen (1), scored by uncertainty (1 - max_prob)
    y_open = np.concatenate([np.zeros(len(conf_seen), dtype=int), np.ones(len(conf_unseen), dtype=int)])
    score_open = np.concatenate([1.0 - conf_seen, 1.0 - conf_unseen])
    open_set_auroc = round(float(roc_auc_score(y_open, score_open)), 4)

    curve: list[dict[str, Any]] = []
    for tau in thresholds:
        t = float(tau)
        accept_mask = conf_seen >= t
        seen_cov = float(np.mean(accept_mask)) * 100.0
        unseen_rej = float(np.mean(conf_unseen < t)) * 100.0
        if np.any(accept_mask):
            sel_acc = float(np.mean(pred_seen[accept_mask] == y_seen_true[accept_mask])) * 100.0
            sel_f1 = float(
                f1_score(
                    y_seen_true[accept_mask],
                    pred_seen[accept_mask],
                    labels=seen_classes,
                    average="macro",
                    zero_division=0,
                )
            )
        else:
            sel_acc = 0.0
            sel_f1 = 0.0
        curve.append(
            {
                "threshold": round(t, 4),
                "seen_coverage_pct": round(seen_cov, 2),
                "selective_seen_accuracy_pct": round(sel_acc, 2),
                "selective_seen_macro_f1": round(sel_f1, 4),
                "unseen_rejection_rate_pct": round(unseen_rej, 2),
            }
        )

    return {
        "open_set_auroc_max_prob": open_set_auroc,
        "mean_seen_max_prob": round(float(np.mean(conf_seen)), 4),
        "mean_unseen_max_prob": round(float(np.mean(conf_unseen)), 4),
        "curve": curve,
    }


def _compute_group_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_classes: list[int],
) -> float:
    """Compute average class-wise F1 restricted to target_classes."""
    per_cls = f1_score(y_true, y_pred, labels=target_classes, average=None, zero_division=0)
    return round(float(np.mean(per_cls)), 4)


def plot_m5b_reliability_gains(
    m4b_metrics: dict[str, Any],
    m5b_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot 3-panel M4b vs M5b final reliability, calibration, and open-set rejection gains."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel 1: Detection FAR vs Seen & Hard Fault Recall
    m4b_norm = m4b_metrics["detection"]["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_two_stage_confirmed"]
    m4b_seen = m4b_metrics["detection"]["seen_faults_summary"]["two_stage_confirmed"]
    m5b_norm = m5b_metrics["detection"]["untouched_test_normal_burden"]["all_untouched_normal"]["alarm_m5b_stack_confirmed"]
    m5b_seen = m5b_metrics["detection"]["seen_faults_summary"]["m5b_stack_confirmed"]

    cats = ["Normal FAR %\n(Lower Better)", "Events / 100h\n(Lower Better)", "Seen Recall %\n(Higher Better)", "Hard (3,9,15)\nRecall %"]
    m4b_vals = [
        m4b_norm["far_pct"],
        m4b_norm["events_per_100h"],
        m4b_seen["mean_recall_pct"],
        m5b_metrics["detection"]["m4b_hard_faults_3_9_15_recall_pct"],
    ]
    m5b_vals = [
        m5b_norm["far_pct"],
        m5b_norm["events_per_100h"],
        m5b_seen["mean_recall_pct"],
        m5b_metrics["detection"]["m5b_hard_faults_3_9_15_recall_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.35
    axes[0].bar(x - w / 2, m4b_vals, width=w, color="#7f7f7f", label="M4b Two-Stage")
    axes[0].bar(x + w / 2, m5b_vals, width=w, color="#1f77b4", label="M5b Multi-Paradigm Stack")
    for xi, v0, v1 in zip(x, m4b_vals, m5b_vals):
        axes[0].text(xi - w / 2, v0 + 1.2, f"{v0:.2f}", ha="center", fontsize=8)
        axes[0].text(xi + w / 2, v1 + 1.2, f"{v1:.2f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=8.5)
    axes[0].set_ylim(0, max(max(m4b_vals), max(m5b_vals)) * 1.18)
    axes[0].set_title("Task A: Low-FAR Multi-Paradigm Stacking")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Diagnosis Macro-F1, Cluster {3,9,15}, Brier, and ECE
    d4b = m4b_metrics["diagnosis"]["test_seen"]["ensemble_smoothed"]
    d5b = m5b_metrics["diagnosis"]["test_seen"]["ensemble_cal_smoothed"]
    d_cats = ["Step Macro-F1\n(x100)", "Run Macro-F1\n(x100)", "Brier Score\n(x100, Lower)", "ECE (10-bin)\n(x100, Lower)"]
    d4b_v = [
        d4b["macro_f1"] * 100.0,
        m4b_metrics["diagnosis"]["test_seen"]["run_level"]["macro_f1"] * 100.0,
        d4b["brier_score"] * 100.0,
        d4b["ece"] * 100.0,
    ]
    d5b_v = [
        d5b["macro_f1"] * 100.0,
        m5b_metrics["diagnosis"]["test_seen"]["run_level"]["macro_f1"] * 100.0,
        d5b["brier_score"] * 100.0,
        d5b["ece"] * 100.0,
    ]
    x2 = np.arange(len(d_cats))
    axes[1].bar(x2 - w / 2, d4b_v, width=w, color="#ff7f0e", alpha=0.85, label="M4b Ensemble (W=5)")
    axes[1].bar(x2 + w / 2, d5b_v, width=w, color="#2ca02c", alpha=0.9, label="M5b Calibrated+Reweighted (W=8)")
    for xi, v0, v1 in zip(x2, d4b_v, d5b_v):
        axes[1].text(xi - w / 2, v0 + 1.5, f"{v0:.2f}", ha="center", fontsize=8)
        axes[1].text(xi + w / 2, v1 + 1.5, f"{v1:.2f}", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(d_cats, fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Task B: Calibrated & Re-Weighted Diagnosis")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Open-Set Selective Prediction Curve (IDV 1,8,13 Rejection vs Seen Coverage)
    curve = m5b_metrics["diagnosis"]["selective_prediction"]["curve"]
    cov = [pt["seen_coverage_pct"] for pt in curve]
    rej = [pt["unseen_rejection_rate_pct"] for pt in curve]
    sel_acc = [pt["selective_seen_accuracy_pct"] for pt in curve]
    taus = [pt["threshold"] for pt in curve]

    axes[2].plot(cov, rej, "o-", color="#d62728", lw=2.0, label="Unseen Rejection (IDV 1,8,13 %)")
    axes[2].plot(cov, sel_acc, "s--", color="#1f77b4", lw=1.8, label="Selective Seen Accuracy (%)")
    for c_pt, r_pt, t_val in zip(cov, rej, taus):
        if t_val in {0.3, 0.5, 0.7, 0.9}:
            axes[2].annotate(f"τ={t_val:.1f}", (c_pt, r_pt), textcoords="offset points", xytext=(-8, 6), fontsize=7.5)
    auroc = m5b_metrics["diagnosis"]["selective_prediction"]["open_set_auroc_max_prob"]
    axes[2].set_xlabel("Seen-Fault Coverage (%)")
    axes[2].set_ylabel("Percentage (%)")
    axes[2].set_xlim(0, 105)
    axes[2].set_ylim(0, 105)
    axes[2].set_title(f"Open-Set Rejection Curve (AUROC = {auroc:.3f})")
    axes[2].legend(loc="lower left", fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_m5b_pipeline(config_path: Path) -> dict[str, Any]:
    """Execute Milestone 5b leakage-free multi-paradigm stacking & calibrated diagnosis upgrade."""
    cfg = load_m5b_config(config_path)
    inp = cfg["input"]
    feat_cfg = cfg["features"]
    out = cfg["outputs"]
    unseen_set = {int(x) for x in inp["unseen_fault_holdout_ids"]}
    sampling_min = float(inp["sampling_minutes"])
    onset_sample = int(inp["test_fault_onset_sample_1based"])
    c_persist = int(cfg["detection_stack"]["consecutive_samples"])

    traj_raw = pd.read_parquet(inp["trajectories_parquet"])
    traj_feat, feat_cols = engineer_m4b_features(
        traj_raw,
        base_cols=FEATURE_COLUMNS,
        rolling_windows=[int(w) for w in feat_cfg["rolling_windows"]],
        ewma_span=int(feat_cfg["ewma_span"]),
        include_diff1=bool(feat_cfg["include_diff1"]),
        include_physical_differentials=bool(feat_cfg["include_physical_differentials"]),
    )

    normal_train_df = traj_feat[traj_feat["evaluation_role"] == "normal_train"].sort_values("sample_idx")
    sup_train_df = traj_feat[traj_feat["evaluation_role"] == "supervised_train"].copy()
    test_df = traj_feat[traj_feat["split_origin"] == "test_file"].copy()

    # ------------------------------------------------------------------
    # Task A: Multi-Paradigm Detection Ensemble (normal_train calibrated)
    # ------------------------------------------------------------------
    print(f"[M5b] Engineered {len(feat_cols)} causal features; fitting Task A multi-paradigm detector...", flush=True)
    det_bundle = fit_multi_paradigm_detector(normal_train_df, sup_train_df, feat_cols, unseen_set, cfg)
    print("[M5b] Task A detector fit complete; scoring 22 test runs...", flush=True)

    scored_by_run: dict[str, pd.DataFrame] = {}
    for run_id, grp in test_df.groupby("run_id", sort=True):
        scored_by_run[str(run_id)] = score_multi_paradigm_run(grp, det_bundle, consecutive_samples=c_persist)

    det_alarm_cols = [
        "alarm_ewma_pca_confirmed",
        "alarm_iforest_confirmed",
        "alarm_temporal_ae_confirmed",
        "alarm_calib_xgb_confirmed",
        "alarm_m5b_stack_confirmed",
    ]
    d00_te_sc = scored_by_run["test_f00"]
    prefault_segs = [sc[sc["sample_idx"] < onset_sample] for rid, sc in scored_by_run.items() if rid != "test_f00"]
    det_normal_burden = {
        "d00_te_only": _evaluate_normal_burden([d00_te_sc], det_alarm_cols, sampling_min),
        "all_untouched_normal": _evaluate_normal_burden([d00_te_sc] + prefault_segs, det_alarm_cols, sampling_min),
    }

    det_map = {
        "ewma_pca_confirmed": "alarm_ewma_pca_confirmed",
        "iforest_confirmed": "alarm_iforest_confirmed",
        "temporal_ae_confirmed": "alarm_temporal_ae_confirmed",
        "calib_xgb_confirmed": "alarm_calib_xgb_confirmed",
        "m5b_stack_confirmed": "alarm_m5b_stack_confirmed",
    }
    per_fault_rows: list[dict[str, Any]] = []
    for fid in range(1, 22):
        rid = f"test_f{fid:02d}"
        sc = scored_by_run[rid]
        is_unseen = bool(sc["is_unseen_fault_holdout"].iloc[0])
        for det_name, acol in det_map.items():
            res = compute_run_detection_delay(sc, acol, onset_sample_1based=onset_sample, sampling_minutes=sampling_min)
            per_fault_rows.append(
                {"run_id": rid, "fault_id": fid, "is_unseen_fault_holdout": is_unseen, "detector": det_name, **res}
            )
    per_fault_df = pd.DataFrame(per_fault_rows)

    det_keys = list(det_map.keys())
    det_seen = _aggregate_fault_group(per_fault_df[~per_fault_df["is_unseen_fault_holdout"]], det_keys)
    det_unseen = _aggregate_fault_group(per_fault_df[per_fault_df["is_unseen_fault_holdout"]], det_keys)

    # Hard faults (IDV 3, 9, 15) comparison vs M4b saved per-fault parquet
    m5b_hard = per_fault_df[
        (per_fault_df["detector"] == "m5b_stack_confirmed") & (per_fault_df["fault_id"].isin([3, 9, 15]))
    ]
    m5b_hard_recall = round(float(m5b_hard["recall"].mean() * 100.0), 2)
    m4b_pf = pd.read_parquet("data/interim/m4b_per_fault_results.parquet")
    m4b_hard = m4b_pf[(m4b_pf["detector"] == "two_stage_confirmed") & (m4b_pf["fault_id"].isin([3, 9, 15]))]
    m4b_hard_recall = round(float(m4b_hard["recall"].mean() * 100.0), 2)

    # ------------------------------------------------------------------
    # Task B: Calibrated & Cost-Sensitive 18-Class Diagnosis Ensemble
    # ------------------------------------------------------------------
    d_cfg = cfg["diagnosis_ensemble"]
    tr_end = int(d_cfg["internal_blocked_train_end"])
    va_start = int(d_cfg["internal_blocked_val_start"])
    w_smooth = int(d_cfg["causal_prob_smooth_window"])
    n_bins = int(d_cfg["n_ece_bins"])

    # Blocked internal temporal validation inside supervised_train (1..360 -> 381..480)
    int_tr = sup_train_df[sup_train_df["sample_idx"] <= tr_end].reset_index(drop=True)
    int_va = sup_train_df[sup_train_df["sample_idx"] >= va_start].reset_index(drop=True)
    le_int = LabelEncoder()
    le_int.fit(sup_train_df["y_diag"].to_numpy(dtype=np.int64))
    seen_classes = [int(c) for c in le_int.classes_]
    cw_int = build_cluster_class_weights(seen_classes, d_cfg["confused_cluster_weights"])
    int_ens = _fit_raw_diagnosis_models(int_tr, feat_cols, le_int, cw_int, cfg)
    int_p_raw = _predict_uncalibrated_ensemble_proba(int_ens, int_va)
    int_p_cal_sm = causal_smooth_probabilities(int_va, int_p_raw, window=w_smooth)
    y_int_true = int_va["y_diag"].to_numpy(dtype=np.int64)
    y_int_raw = le_int.inverse_transform(np.argmax(int_p_raw, axis=1))
    y_int_sm = le_int.inverse_transform(np.argmax(int_p_cal_sm, axis=1))
    print(f"[M5b] Blocked validation complete; fitting 3-fold OOF + full 18-class ensemble...", flush=True)

    # Full 18-class fit + OOF calibration on all 18 supervised_train runs
    ens_bundle = fit_calibrated_diagnosis_ensemble(sup_train_df, feat_cols, unseen_set, cfg)
    le = ens_bundle["label_encoder"]

    oof_brier_raw, oof_ece_raw = compute_multiclass_brier_and_ece(
        ens_bundle["oof_y_true"], ens_bundle["oof_probs_raw"], seen_classes, n_bins=n_bins
    )
    oof_brier_cal, oof_ece_cal = compute_multiclass_brier_and_ece(
        ens_bundle["oof_y_true"], ens_bundle["oof_probs_cal"], seen_classes, n_bins=n_bins
    )

    test_seen_active = (
        test_df[(test_df["evaluation_role"] == "untouched_test_seen_fault") & (test_df["is_fault_active"] == 1)]
        .sort_values(["run_id", "sample_idx"])
        .reset_index(drop=True)
    )
    probs_raw, probs_cal = predict_calibrated_diagnosis_proba(ens_bundle, test_seen_active)
    probs_cal_sm = causal_smooth_probabilities(test_seen_active, probs_cal, window=w_smooth)

    y_true = test_seen_active["y_diag"].to_numpy(dtype=np.int64)
    y_pred_raw = le.inverse_transform(np.argmax(probs_raw, axis=1))
    y_pred_cal = le.inverse_transform(np.argmax(probs_cal, axis=1))
    y_pred_sm = le.inverse_transform(np.argmax(probs_cal_sm, axis=1))

    brier_raw, ece_raw = compute_multiclass_brier_and_ece(y_true, probs_raw, seen_classes, n_bins=n_bins)
    brier_cal, ece_cal = compute_multiclass_brier_and_ece(y_true, probs_cal, seen_classes, n_bins=n_bins)
    brier_sm, ece_sm = compute_multiclass_brier_and_ece(y_true, probs_cal_sm, seen_classes, n_bins=n_bins)

    # Run-level diagnosis via mean calibrated+smoothed probability per run
    run_true, run_pred = [], []
    probs_df = pd.DataFrame(probs_cal_sm, index=test_seen_active.index)
    for _, grp in test_seen_active.groupby("run_id", sort=True):
        mean_p = probs_df.loc[grp.index].mean(axis=0).to_numpy()
        run_true.append(int(grp["y_diag"].iloc[0]))
        run_pred.append(int(le.inverse_transform([int(np.argmax(mean_p))])[0]))

    # Open-Set Selective Prediction Curve on active test_unseen_fault (IDV [1, 8, 13]) vs test_seen_active
    test_unseen_active = (
        test_df[(test_df["evaluation_role"] == "untouched_test_unseen_fault") & (test_df["is_fault_active"] == 1)]
        .sort_values(["run_id", "sample_idx"])
        .reset_index(drop=True)
    )
    _, unseen_cal = predict_calibrated_diagnosis_proba(ens_bundle, test_unseen_active)
    unseen_cal_sm = causal_smooth_probabilities(test_unseen_active, unseen_cal, window=w_smooth)

    thresholds = [float(t) for t in d_cfg["selective_prediction_thresholds"]] + [ens_bundle["tau_oof_90cov"]]
    thresholds = sorted({round(t, 4) for t in thresholds})
    selective_curve = compute_selective_prediction_curve(
        y_seen_true=y_true,
        probs_seen=probs_cal_sm,
        probs_unseen=unseen_cal_sm,
        seen_classes=seen_classes,
        label_encoder=le,
        thresholds=thresholds,
    )
    oof_tau_pt = [pt for pt in selective_curve["curve"] if abs(pt["threshold"] - round(ens_bundle["tau_oof_90cov"], 4)) < 1e-4][0]

    metrics = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "feature_count": len(feat_cols),
        "consecutive_samples": c_persist,
        "detection": {
            "calibration": {
                "ewma_pca_t2_limit": round(det_bundle["t2_limit"], 4),
                "ewma_pca_q_limit": round(det_bundle["q_limit"], 4),
                "iforest_threshold": round(det_bundle["if_thresh"], 6),
                "ae_q_limit": round(float(det_bundle["ae_bundle"]["q_ae_limit"]), 4),
                "xgb_prob_threshold": round(det_bundle["xgb_prob_thresh"], 6),
                "m5b_stack_threshold": round(det_bundle["stack_thresh"], 6),
                "val_stack_max": round(det_bundle["val_stack_max"], 6),
                "guard_band": det_bundle["guard_band"],
                "paradigm_weights": det_bundle["weights"],
            },
            "untouched_test_normal_burden": det_normal_burden,
            "seen_faults_summary": det_seen,
            "unseen_faults_summary": det_unseen,
            "m4b_hard_faults_3_9_15_recall_pct": m4b_hard_recall,
            "m5b_hard_faults_3_9_15_recall_pct": m5b_hard_recall,
        },
        "diagnosis": {
            "n_seen_classes": len(seen_classes),
            "causal_prob_smooth_window": w_smooth,
            "temperature": ens_bundle["temperature"],
            "oof_tau_90cov": ens_bundle["tau_oof_90cov"],
            "confused_cluster_weights": {str(k): v for k, v in ens_bundle["class_weight_map"].items() if v != 1.0},
            "oof_calibration_check": {
                "raw": {"brier_score": oof_brier_raw, "ece": oof_ece_raw},
                "temperature_calibrated": {"brier_score": oof_brier_cal, "ece": oof_ece_cal},
            },
            "internal_blocked_val": {
                "raw_macro_f1": round(float(f1_score(y_int_true, y_int_raw, labels=seen_classes, average="macro")), 4),
                "cal_smoothed_macro_f1": round(float(f1_score(y_int_true, y_int_sm, labels=seen_classes, average="macro")), 4),
            },
            "test_seen": {
                "ensemble_raw": {
                    "macro_f1": round(float(f1_score(y_true, y_pred_raw, labels=seen_classes, average="macro")), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred_raw)), 4),
                    "brier_score": brier_raw,
                    "ece": ece_raw,
                },
                "ensemble_cal_raw": {
                    "macro_f1": round(float(f1_score(y_true, y_pred_cal, labels=seen_classes, average="macro")), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred_cal)), 4),
                    "brier_score": brier_cal,
                    "ece": ece_cal,
                },
                "ensemble_cal_smoothed": {
                    "macro_f1": round(float(f1_score(y_true, y_pred_sm, labels=seen_classes, average="macro")), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred_sm)), 4),
                    "brier_score": brier_sm,
                    "ece": ece_sm,
                    "cluster_3_9_15_macro_f1": _compute_group_macro_f1(y_true, y_pred_sm, [3, 9, 15]),
                    "cluster_10_16_macro_f1": _compute_group_macro_f1(y_true, y_pred_sm, [10, 16]),
                },
                "run_level": {
                    "runs_correct": int(sum(t == p for t, p in zip(run_true, run_pred))),
                    "total_runs": len(run_true),
                    "macro_f1": round(float(f1_score(run_true, run_pred, labels=seen_classes, average="macro")), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(run_true, run_pred)), 4),
                },
            },
            "selective_prediction": {
                **selective_curve,
                "oof_90cov_operating_point": oof_tau_pt,
            },
        },
    }

    models_dir = Path(out["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(det_bundle, models_dir / "detection_stack.joblib")
    ens_to_save = {k: v for k, v in ens_bundle.items() if not str(k).startswith("oof_probs_")}
    joblib.dump(ens_to_save, models_dir / "diagnosis_ensemble.joblib")

    metrics_path = Path(out["metrics_json"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    per_fault_path = Path(out["per_fault_parquet"])
    per_fault_path.parent.mkdir(parents=True, exist_ok=True)
    per_fault_df.to_parquet(per_fault_path, index=False)

    m4b_metrics = json.loads(Path(inp["m4b_metrics_json"]).read_text(encoding="utf-8"))
    plot_m5b_reliability_gains(m4b_metrics, metrics, Path(out["fig_final_gains"]))

    return {
        "metrics": metrics,
        "per_fault_df": per_fault_df,
        "metrics_path": str(metrics_path),
        "per_fault_path": str(per_fault_path),
        "fig_path": str(out["fig_final_gains"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 5b Calibrated Reliability Upgrade.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m5b_reliability_upgrade.yaml"),
        help="Path to M5b YAML configuration.",
    )
    args = parser.parse_args()
    res = run_m5b_pipeline(args.config)
    m = res["metrics"]
    print(f"M5b complete ({m['feature_count']} causal features, c={m['consecutive_samples']})")
    for k, r in m["detection"]["untouched_test_normal_burden"]["all_untouched_normal"].items():
        print(f"  Normal FAR {k}: {r['far_pct']:.2f}% ({r['alarm_events']} events, {r['events_per_100h']:.2f}/100h)")
    print("Seen Faults (18):", json.dumps(m["detection"]["seen_faults_summary"]["m5b_stack_confirmed"]))
    print("Unseen Faults (1,8,13):", json.dumps(m["detection"]["unseen_faults_summary"]["m5b_stack_confirmed"]))
    print("Hard Faults (3,9,15) recall %:", m["detection"]["m5b_hard_faults_3_9_15_recall_pct"])
    print("Diagnosis Upgrade:", json.dumps(m["diagnosis"]["test_seen"]))
    print("Selective OOF Operating Point:", json.dumps(m["diagnosis"]["selective_prediction"]["oof_90cov_operating_point"]))


if __name__ == "__main__":
    main()
