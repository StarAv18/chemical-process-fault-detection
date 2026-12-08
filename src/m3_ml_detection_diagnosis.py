"""Milestone 3: Process-Aware Causal Feature Engineering & ML Detection/Diagnosis.

Builds strictly causal within-run dynamic features (raw + diff1 + trailing rolling
mean/std), trains normal-only anomaly detectors (Isolation Forest, One-Class SVM)
and supervised binary/multi-class models (Random Forest, XGBoost) with strict
train-only scaling and unseen-fault (IDV 1, 8, 13) exclusion, evaluates against
M2 baselines under identical 3-step persistence, and generates reports & figures.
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
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import yaml

from src.m1_build_protocol import FEATURE_COLUMNS
from src.m2_classical_baselines import (
    _aggregate_fault_group,
    _evaluate_normal_burden,
    apply_persistence_filter,
    compute_run_detection_delay,
)


def load_m3_config(config_path: Path) -> dict[str, Any]:
    """Load Milestone 3 YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def engineer_causal_features(
    df: pd.DataFrame,
    base_cols: list[str] = FEATURE_COLUMNS,
    rolling_window: int = 10,
    include_diff1: bool = True,
    include_rolling_mean: bool = True,
    include_rolling_std: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct strictly causal within-run lag-difference and rolling features."""
    if df.empty:
        return df.copy(), list(base_cols)

    blocks: list[pd.DataFrame] = []
    engineered_names: list[str] = list(base_cols)
    if include_diff1:
        engineered_names.extend([f"{c}_diff1" for c in base_cols])
    if include_rolling_mean:
        engineered_names.extend([f"{c}_rmean{rolling_window}" for c in base_cols])
    if include_rolling_std:
        engineered_names.extend([f"{c}_rstd{rolling_window}" for c in base_cols])

    for _, grp in df.groupby("run_id", sort=False):
        g = grp.sort_values("sample_idx").copy()
        extra_cols: dict[str, np.ndarray] = {}
        raw_block = g[base_cols]

        if include_diff1:
            diff_df = raw_block.diff(1).fillna(0.0)
            for c in base_cols:
                extra_cols[f"{c}_diff1"] = diff_df[c].to_numpy(dtype=np.float64)

        if include_rolling_mean:
            rmean_df = raw_block.rolling(window=rolling_window, min_periods=1).mean()
            for c in base_cols:
                extra_cols[f"{c}_rmean{rolling_window}"] = rmean_df[c].to_numpy(dtype=np.float64)

        if include_rolling_std:
            rstd_df = raw_block.rolling(window=rolling_window, min_periods=1).std(ddof=0).fillna(0.0)
            for c in base_cols:
                extra_cols[f"{c}_rstd{rolling_window}"] = rstd_df[c].to_numpy(dtype=np.float64)

        if extra_cols:
            g = pd.concat([g, pd.DataFrame(extra_cols, index=g.index)], axis=1)
        blocks.append(g)

    out_df = pd.concat(blocks, axis=0).sort_index()
    return out_df, engineered_names


def _assert_normal_only_rows(df: pd.DataFrame, context: str) -> None:
    if df.empty:
        raise ValueError(f"{context}: normal training DataFrame is empty.")
    if "split_origin" in df.columns and (df["split_origin"] == "test_file").any():
        raise RuntimeError(f"Leakage guard ({context}): test_file rows detected!")
    if "fault_id" in df.columns and (df["fault_id"] != 0).any():
        raise RuntimeError(f"Leakage guard ({context}): faulty rows detected!")


def _assert_supervised_train_rows(
    df: pd.DataFrame,
    unseen_fault_ids: set[int],
    context: str,
    allow_normal: bool = True,
) -> None:
    if df.empty:
        raise ValueError(f"{context}: supervised training DataFrame is empty.")
    if "split_origin" in df.columns and (df["split_origin"] == "test_file").any():
        raise RuntimeError(f"Leakage guard ({context}): test_file rows detected!")
    if "is_unseen_fault_holdout" in df.columns and df["is_unseen_fault_holdout"].any():
        raise RuntimeError(f"Leakage guard ({context}): unseen-fault holdout rows detected!")
    if "fault_id" in df.columns:
        faults_present = set(int(v) for v in df["fault_id"].unique())
        if faults_present.intersection(unseen_fault_ids):
            raise RuntimeError(f"Leakage guard ({context}): held-out unseen faults {unseen_fault_ids} detected!")
        if not allow_normal and 0 in faults_present:
            raise RuntimeError(f"Leakage guard ({context}): fault_id=0 rows passed to fault diagnosis trainer!")


def fit_normal_only_detectors(
    df_normal: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit StandardScaler, IsolationForest, and OneClassSVM strictly on normal_train."""
    _assert_normal_only_rows(df_normal, "fit_normal_only_detectors")
    X = df_normal[feature_cols].to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if_cfg = cfg["detection"]["isolation_forest"]
    iso_forest = IsolationForest(
        n_estimators=int(if_cfg["n_estimators"]),
        contamination=float(if_cfg["contamination"]),
        random_state=int(if_cfg["random_state"]),
        n_jobs=int(if_cfg.get("n_jobs", 4)),
    )
    iso_forest.fit(X_scaled)

    svm_cfg = cfg["detection"]["one_class_svm"]
    ocsvm = OneClassSVM(
        kernel=str(svm_cfg["kernel"]),
        gamma=str(svm_cfg["gamma"]),
        nu=float(svm_cfg["nu"]),
    )
    ocsvm.fit(X_scaled)

    return {
        "scaler": scaler,
        "isolation_forest": iso_forest,
        "one_class_svm": ocsvm,
        "feature_cols": list(feature_cols),
        "n_fit_samples": int(len(df_normal)),
    }


def fit_supervised_binary_detectors(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    unseen_fault_ids: set[int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit binary RF & XGBoost detectors on normal_train + supervised_train (18 seen faults)."""
    _assert_supervised_train_rows(df_train, unseen_fault_ids, "fit_supervised_binary_detectors", allow_normal=True)
    X = df_train[feature_cols].to_numpy(dtype=np.float64)
    y = df_train["y_detect"].to_numpy(dtype=np.int64)

    rf_cfg = cfg["detection"]["random_forest"]
    rf = RandomForestClassifier(
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=int(rf_cfg["max_depth"]),
        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
        class_weight=str(rf_cfg["class_weight"]),
        random_state=int(rf_cfg["random_state"]),
        n_jobs=int(rf_cfg["n_jobs"]),
    )
    rf.fit(X, y)

    xgb_cfg = cfg["detection"]["xgboost"]
    sample_weights = compute_sample_weight(class_weight="balanced", y=y)
    xgb = XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        tree_method=str(xgb_cfg.get("tree_method", "hist")),
        eval_metric="logloss",
        random_state=int(xgb_cfg["random_state"]),
        n_jobs=int(xgb_cfg["n_jobs"]),
    )
    xgb.fit(X, y, sample_weight=sample_weights)

    return {
        "rf_binary": rf,
        "xgb_binary": xgb,
        "feature_cols": list(feature_cols),
        "n_fit_samples": int(len(df_train)),
    }


def fit_diagnosis_classifiers(
    df_fault_train: pd.DataFrame,
    feature_cols: list[str],
    unseen_fault_ids: set[int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit 18-class RF & XGBoost fault diagnosis models strictly on supervised_train."""
    _assert_supervised_train_rows(df_fault_train, unseen_fault_ids, "fit_diagnosis_classifiers", allow_normal=False)
    X = df_fault_train[feature_cols].to_numpy(dtype=np.float64)
    y_raw = df_fault_train["y_diag"].to_numpy(dtype=np.int64)

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)

    rf_cfg = cfg["diagnosis"]["random_forest"]
    rf_diag = RandomForestClassifier(
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=int(rf_cfg["max_depth"]),
        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
        class_weight=str(rf_cfg["class_weight"]),
        random_state=int(rf_cfg["random_state"]),
        n_jobs=int(rf_cfg["n_jobs"]),
    )
    rf_diag.fit(X, y_raw)

    xgb_cfg = cfg["diagnosis"]["xgboost"]
    xgb_diag = XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        tree_method=str(xgb_cfg.get("tree_method", "hist")),
        eval_metric="mlogloss",
        random_state=int(xgb_cfg["random_state"]),
        n_jobs=int(xgb_cfg["n_jobs"]),
    )
    xgb_diag.fit(X, y_enc)

    return {
        "rf_diag": rf_diag,
        "xgb_diag": xgb_diag,
        "label_encoder": le,
        "feature_cols": list(feature_cols),
        "seen_classes": [int(c) for c in le.classes_],
    }


def score_detection_run(
    run_df: pd.DataFrame,
    norm_bundle: dict[str, Any],
    sup_bundle: dict[str, Any],
    consecutive_samples: int = 3,
) -> pd.DataFrame:
    """Score a single trajectory chronologically across all 4 M3 binary detectors."""
    grp = run_df.sort_values("sample_idx").reset_index(drop=True)
    feat_cols = norm_bundle["feature_cols"]
    X = grp[feat_cols].to_numpy(dtype=np.float64)

    X_norm_scaled = norm_bundle["scaler"].transform(X)
    if_raw = norm_bundle["isolation_forest"].predict(X_norm_scaled) == -1
    svm_raw = norm_bundle["one_class_svm"].predict(X_norm_scaled) == -1

    rf_raw = sup_bundle["rf_binary"].predict(X) == 1
    xgb_raw = sup_bundle["xgb_binary"].predict(X) == 1

    out = grp[["run_id", "fault_id", "sample_idx", "time_minutes", "is_fault_active", "is_unseen_fault_holdout", "evaluation_role"]].copy()
    raw_map = {
        "iforest": if_raw,
        "ocsvm": svm_raw,
        "rf_binary": rf_raw,
        "xgb_binary": xgb_raw,
    }
    for name, raw_flags in raw_map.items():
        out[f"alarm_{name}_raw"] = raw_flags
        out[f"alarm_{name}_confirmed"] = apply_persistence_filter(raw_flags, consecutive_samples=consecutive_samples)
    return out


def evaluate_diagnosis_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[int],
) -> dict[str, Any]:
    """Compute Macro-F1, Balanced Accuracy, per-class metrics, and confusion matrix."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    overall_acc = float(np.mean(y_true == y_pred))

    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    per_class = []
    for idx, cls_id in enumerate(classes):
        per_class.append(
            {
                "fault_id": int(cls_id),
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1": round(float(f1_arr[idx]), 4),
                "support": int(sup[idx]),
            }
        )

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return {
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "accuracy": round(overall_acc, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def plot_detection_tradeoff(
    m2_metrics: dict[str, Any],
    m3_det_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot Normal FAR (%) vs Mean Detection Delay (minutes) comparing M2 & M3 detectors."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    points: list[tuple[str, float, float, float, str]] = []

    m2_norm = m2_metrics["untouched_test_normal_burden"]["all_untouched_normal"]
    m2_seen = m2_metrics["seen_faults_summary"]
    m2_map = [
        ("M2 Univariate", "alarm_univariate_confirmed", "univariate_confirmed", "#7f7f7f"),
        ("M2 PCA T2 or Q", "alarm_pca_combined_confirmed", "pca_combined_confirmed", "#1f77b4"),
    ]
    for label, norm_k, seen_k, color in m2_map:
        points.append((
            label,
            float(m2_norm[norm_k]["far_pct"]),
            float(m2_seen[seen_k]["mean_delay_minutes_detected"]),
            float(m2_seen[seen_k]["mean_recall_pct"]),
            color,
        ))

    m3_norm = m3_det_metrics["untouched_test_normal_burden"]["all_untouched_normal"]
    m3_seen = m3_det_metrics["seen_faults_summary"]
    m3_map = [
        ("M3 Isolation Forest", "alarm_iforest_confirmed", "iforest_confirmed", "#2ca02c"),
        ("M3 One-Class SVM", "alarm_ocsvm_confirmed", "ocsvm_confirmed", "#9467bd"),
        ("M3 Random Forest", "alarm_rf_binary_confirmed", "rf_binary_confirmed", "#ff7f0e"),
        ("M3 XGBoost", "alarm_xgb_binary_confirmed", "xgb_binary_confirmed", "#d62728"),
    ]
    for label, norm_k, seen_k, color in m3_map:
        delay_val = m3_seen[seen_k]["mean_delay_minutes_detected"]
        points.append((
            label,
            float(m3_norm[norm_k]["far_pct"]),
            float(delay_val) if delay_val is not None else 2400.0,
            float(m3_seen[seen_k]["mean_recall_pct"]),
            color,
        ))

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for label, far, delay_min, recall_pct, color in points:
        ax.scatter(far, delay_min, s=160, color=color, alpha=0.9, edgecolors="black", linewidths=0.8)
        ax.annotate(
            f"{label}\n(Recall {recall_pct:.1f}%)",
            (far, delay_min),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
        )

    ax.set_xlabel("Untouched Normal Test FAR (%, 4,320 samples / 216 h)")
    ax.set_ylabel("Seen-Fault Mean Detection Delay (minutes after onset)")
    ax.set_title("M2 vs. M3 Detection Trade-Off: Normal FAR vs. Mean Detection Delay (c=3 Persistence)")
    ax.set_xlim(-2.0, 79.0)
    ax.set_ylim(-15.0, 248.0)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    classes: list[int],
    model_name: str,
    macro_f1: float,
    out_path: Path,
) -> None:
    """Plot row-normalized 18x18 fault diagnosis confusion matrix heatmap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), np.where(row_sums > 0, row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(10.5, 9.0))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ticks = np.arange(len(classes))
    labels = [f"IDV {c}" for c in classes]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Predicted Fault Class")
    ax.set_ylabel("True Fault Class")
    ax.set_title(f"M3 Seen-Fault Diagnosis Confusion Matrix ({model_name}, Macro-F1 = {macro_f1:.3f})")

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j]
            if val >= 0.05:
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="white" if val > 0.55 else "black",
                    fontsize=7,
                )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def render_m3_report(
    metrics: dict[str, Any],
    m2_metrics: dict[str, Any],
    per_fault_df: pd.DataFrame,
) -> str:
    """Render reports/m3_ml_detection_diagnosis_report.md."""
    det = metrics["detection"]
    diag = metrics["diagnosis"]
    m2_norm = m2_metrics["untouched_test_normal_burden"]["all_untouched_normal"]
    m2_seen = m2_metrics["seen_faults_summary"]
    m2_unseen = m2_metrics["unseen_faults_summary"]

    lines: list[str] = [
        "# Milestone 3 Report — Process-Aware ML Detection & 18-Class Fault Diagnosis",
        "",
        f"- **Generated:** {metrics['generated_utc']}",
        f"- **Feature Set:** `{metrics['feature_count']}` strictly causal within-run features (`52` raw + `diff1` + `rolling_mean(10)` + `rolling_std(10)`)",
        f"- **Detection Confirmation Rule:** `{metrics['consecutive_samples']}` consecutive samples (`9` min) — identical to M2",
        f"- **Unseen-Fault Holdout (`IDV [1, 8, 13]`):** Strictly excluded from all supervised training (`detection` and `diagnosis`)",
        "",
        "## 1. Task A — Normal FAR & Detection Performance Comparison (M2 vs. M3, `c = 3`)",
        "",
        "| Model | Regime | Normal FAR (%) | Normal Events/100h | Seen Recall (%) | Seen Mean Delay (min) | Unseen (`1,8,13`) Recall (%) | Unseen Delay (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    rows_comp = [
        (
            "M2 Univariate Shewhart",
            "Normal-only",
            m2_norm["alarm_univariate_confirmed"]["far_pct"],
            m2_norm["alarm_univariate_confirmed"]["events_per_100h"],
            m2_seen["univariate_confirmed"]["mean_recall_pct"],
            m2_seen["univariate_confirmed"]["mean_delay_minutes_detected"],
            m2_unseen["univariate_confirmed"]["mean_recall_pct"],
            m2_unseen["univariate_confirmed"]["mean_delay_minutes_detected"],
        ),
        (
            "M2 PCA ($T^2 \\lor Q$)",
            "Normal-only",
            m2_norm["alarm_pca_combined_confirmed"]["far_pct"],
            m2_norm["alarm_pca_combined_confirmed"]["events_per_100h"],
            m2_seen["pca_combined_confirmed"]["mean_recall_pct"],
            m2_seen["pca_combined_confirmed"]["mean_delay_minutes_detected"],
            m2_unseen["pca_combined_confirmed"]["mean_recall_pct"],
            m2_unseen["pca_combined_confirmed"]["mean_delay_minutes_detected"],
        ),
    ]
    for label, regime, norm_k, sum_k in [
        ("M3 Isolation Forest", "Normal-only", "alarm_iforest_confirmed", "iforest_confirmed"),
        ("M3 One-Class SVM", "Normal-only", "alarm_ocsvm_confirmed", "ocsvm_confirmed"),
        ("M3 Random Forest (bin)", "Supervised (18 seen)", "alarm_rf_binary_confirmed", "rf_binary_confirmed"),
        ("M3 XGBoost (bin)", "Supervised (18 seen)", "alarm_xgb_binary_confirmed", "xgb_binary_confirmed"),
    ]:
        n_row = det["untouched_test_normal_burden"]["all_untouched_normal"][norm_k]
        s_row = det["seen_faults_summary"][sum_k]
        u_row = det["unseen_faults_summary"][sum_k]
        rows_comp.append((
            label,
            regime,
            n_row["far_pct"],
            n_row["events_per_100h"],
            s_row["mean_recall_pct"],
            s_row["mean_delay_minutes_detected"],
            u_row["mean_recall_pct"],
            u_row["mean_delay_minutes_detected"],
        ))

    for label, regime, far, ev, s_rec, s_del, u_rec, u_del in rows_comp:
        sd = f"{s_del:.1f}" if s_del is not None else "N/A"
        ud = f"{u_del:.1f}" if u_del is not None else "N/A"
        lines.append(f"| {label} | {regime} | {far:.2f}% | {ev:.2f} | {s_rec:.2f}% | {sd} | {u_rec:.2f}% | {ud} |")

    lines.extend(
        [
            "",
            "### Hard-Fault (`IDV 3, 9, 15`) & Unseen-Fault (`IDV 1, 8, 13`) Detection Spotlight",
            "",
            "| Fault ID | Unseen Holdout | PCA $T^2 \\lor Q$ Recall | IForest Recall | OCSVM Recall | RF (bin) Recall | XGB (bin) Recall |",
            "|---:|:---:|---:|---:|---:|---:|---:|",
        ]
    )
    m2_pf = pd.read_parquet("data/interim/m2_per_fault_detection.parquet")
    m2_sub = m2_pf[m2_pf["detector"] == "pca_combined_confirmed"].set_index("fault_id")
    for fid in [1, 8, 13, 3, 9, 15]:
        sub = per_fault_df[per_fault_df["fault_id"] == fid].set_index("detector")
        tag = "Yes" if fid in {1, 8, 13} else "No"
        lines.append(
            f"| `IDV {fid}` | {tag} | {100.0 * m2_sub.loc[fid, 'recall']:.2f}% | "
            f"{100.0 * sub.loc['iforest_confirmed', 'recall']:.2f}% | "
            f"{100.0 * sub.loc['ocsvm_confirmed', 'recall']:.2f}% | "
            f"{100.0 * sub.loc['rf_binary_confirmed', 'recall']:.2f}% | "
            f"{100.0 * sub.loc['xgb_binary_confirmed', 'recall']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Task B — Supervised 18-Class Fault Diagnosis (`y_diag`, 14,400 Active Test Samples)",
            "",
            f"- **Internal Chronological Blocked Validation (`supervised_train` `1..360` $\\rightarrow$ `381..480`):** "
            f"RF Macro-F1 = `{diag['internal_blocked_val']['rf']['macro_f1']:.4f}`, "
            f"XGBoost Macro-F1 = `{diag['internal_blocked_val']['xgb']['macro_f1']:.4f}`",
            "",
            "| Classifier | Untouched Seen-Fault Macro-F1 | Balanced Accuracy | Sample Accuracy |",
            "|---|---:|---:|---:|",
            f"| Random Forest (18-class) | {diag['test_seen']['rf']['macro_f1']:.4f} | {diag['test_seen']['rf']['balanced_accuracy']:.4f} | {diag['test_seen']['rf']['accuracy']:.4f} |",
            f"| XGBoost (18-class) | {diag['test_seen']['xgb']['macro_f1']:.4f} | {diag['test_seen']['xgb']['balanced_accuracy']:.4f} | {diag['test_seen']['xgb']['accuracy']:.4f} |",
            "",
            "### Open-Set Confidence Rejection Behavior (`XGBoost`, Seen vs. Unseen `IDV [1, 8, 13]`)",
            "",
            "| Max-Softmax Confidence Threshold $\\tau$ | Seen-Fault Rejection Rate (%) | Unseen-Fault (`IDV 1, 8, 13`) Rejection Rate (%) |",
            "|---:|---:|---:|",
        ]
    )
    for row in diag["open_set_rejection_xgb"]:
        lines.append(
            f"| {row['threshold']:.2f} | {row['seen_rejected_pct']:.2f}% | {row['unseen_rejected_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Diagnostic Figures",
            "",
            "- [m3_detection_tradeoff_far_vs_delay.png](figures/m3_detection_tradeoff_far_vs_delay.png)",
            "- [m3_diagnosis_confusion_matrix.png](figures/m3_diagnosis_confusion_matrix.png)",
        ]
    )
    return "\n".join(lines) + "\n"


def run_m3_pipeline(config_path: Path) -> dict[str, Any]:
    """Execute Milestone 3 feature engineering, detection, diagnosis, and artifact export."""
    cfg = load_m3_config(config_path)
    inp = cfg["input"]
    feat_cfg = cfg["features"]
    out = cfg["outputs"]
    unseen_set = {int(x) for x in inp["unseen_fault_holdout_ids"]}
    onset_sample = int(inp["test_fault_onset_sample_1based"])
    sampling_min = float(inp["sampling_minutes"])
    c_persist = int(cfg["detection"]["consecutive_samples"])

    traj_raw = pd.read_parquet(inp["trajectories_parquet"])
    traj_feat, feat_cols = engineer_causal_features(
        traj_raw,
        base_cols=FEATURE_COLUMNS,
        rolling_window=int(feat_cfg["rolling_window"]),
        include_diff1=bool(feat_cfg["include_diff1"]),
        include_rolling_mean=bool(feat_cfg["include_rolling_mean"]),
        include_rolling_std=bool(feat_cfg["include_rolling_std"]),
    )

    normal_train_df = traj_feat[traj_feat["evaluation_role"] == "normal_train"].sort_values("sample_idx")
    sup_train_df = traj_feat[traj_feat["evaluation_role"] == "supervised_train"].copy()
    test_df = traj_feat[traj_feat["split_origin"] == "test_file"].copy()

    # 1. Internal normal-only calibration check (d00 1..350 -> 351..500)
    norm_fit_int = normal_train_df[normal_train_df["sub_segment_role"] == "normal_train_fit"]
    norm_val_int = normal_train_df[normal_train_df["sub_segment_role"] == "normal_val_internal"]
    int_norm_bundle = fit_normal_only_detectors(norm_fit_int, feat_cols, cfg)
    int_sup_bundle = fit_supervised_binary_detectors(
        pd.concat([norm_fit_int, sup_train_df], ignore_index=True),
        feat_cols,
        unseen_set,
        cfg,
    )
    scored_int_val = score_detection_run(norm_val_int, int_norm_bundle, int_sup_bundle, consecutive_samples=c_persist)
    det_alarm_cols = [
        "alarm_iforest_confirmed",
        "alarm_ocsvm_confirmed",
        "alarm_rf_binary_confirmed",
        "alarm_xgb_binary_confirmed",
    ]
    internal_val_burden = _evaluate_normal_burden([scored_int_val], det_alarm_cols, sampling_min)

    # 2. Final Task A models fitted on full normal_train (and supervised_train for RF/XGB)
    norm_bundle = fit_normal_only_detectors(normal_train_df, feat_cols, cfg)
    sup_bin_bundle = fit_supervised_binary_detectors(
        pd.concat([normal_train_df, sup_train_df], ignore_index=True),
        feat_cols,
        unseen_set,
        cfg,
    )

    scored_by_run: dict[str, pd.DataFrame] = {}
    for run_id, grp in test_df.groupby("run_id", sort=True):
        scored_by_run[str(run_id)] = score_detection_run(grp, norm_bundle, sup_bin_bundle, consecutive_samples=c_persist)

    d00_te_sc = scored_by_run["test_f00"]
    prefault_segs = [sc[sc["sample_idx"] < onset_sample] for rid, sc in scored_by_run.items() if rid != "test_f00"]
    det_normal_burden = {
        "d00_te_only": _evaluate_normal_burden([d00_te_sc], det_alarm_cols, sampling_min),
        "all_untouched_normal": _evaluate_normal_burden([d00_te_sc] + prefault_segs, det_alarm_cols, sampling_min),
    }

    det_map = {
        "iforest_confirmed": "alarm_iforest_confirmed",
        "ocsvm_confirmed": "alarm_ocsvm_confirmed",
        "rf_binary_confirmed": "alarm_rf_binary_confirmed",
        "xgb_binary_confirmed": "alarm_xgb_binary_confirmed",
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
    det_seen_summary = _aggregate_fault_group(per_fault_df[~per_fault_df["is_unseen_fault_holdout"]], det_keys)
    det_unseen_summary = _aggregate_fault_group(per_fault_df[per_fault_df["is_unseen_fault_holdout"]], det_keys)

    # 3. Task B: 18-class Diagnosis (internal blocked val + untouched test evaluation)
    train_end = int(cfg["diagnosis"]["internal_blocked_train_end"])
    val_start = int(cfg["diagnosis"]["internal_blocked_val_start"])
    diag_int_tr = sup_train_df[sup_train_df["sample_idx"] <= train_end]
    diag_int_va = sup_train_df[sup_train_df["sample_idx"] >= val_start]
    int_diag_bundle = fit_diagnosis_classifiers(diag_int_tr, feat_cols, unseen_set, cfg)
    seen_classes = int_diag_bundle["seen_classes"]

    X_int_va = diag_int_va[feat_cols].to_numpy(dtype=np.float64)
    y_int_va = diag_int_va["y_diag"].to_numpy(dtype=np.int64)
    int_rf_eval = evaluate_diagnosis_predictions(y_int_va, int_diag_bundle["rf_diag"].predict(X_int_va), seen_classes)
    int_xgb_pred = int_diag_bundle["label_encoder"].inverse_transform(int_diag_bundle["xgb_diag"].predict(X_int_va))
    int_xgb_eval = evaluate_diagnosis_predictions(y_int_va, int_xgb_pred, seen_classes)

    # Final diagnosis fit on all 18 supervised_train runs (8,640 active rows)
    diag_bundle = fit_diagnosis_classifiers(sup_train_df, feat_cols, unseen_set, cfg)
    test_seen_active = test_df[(test_df["evaluation_role"] == "untouched_test_seen_fault") & (test_df["is_fault_active"] == 1)]
    X_test_seen = test_seen_active[feat_cols].to_numpy(dtype=np.float64)
    y_test_seen = test_seen_active["y_diag"].to_numpy(dtype=np.int64)

    rf_test_pred = diag_bundle["rf_diag"].predict(X_test_seen)
    xgb_test_proba = diag_bundle["xgb_diag"].predict_proba(X_test_seen)
    xgb_test_pred = diag_bundle["label_encoder"].inverse_transform(np.argmax(xgb_test_proba, axis=1))

    rf_test_eval = evaluate_diagnosis_predictions(y_test_seen, rf_test_pred, seen_classes)
    xgb_test_eval = evaluate_diagnosis_predictions(y_test_seen, xgb_test_pred, seen_classes)

    # Open-set confidence rejection check on untouched unseen faults (IDV 1, 8, 13)
    test_unseen_active = test_df[(test_df["evaluation_role"] == "untouched_test_unseen_fault") & (test_df["is_fault_active"] == 1)]
    xgb_unseen_proba = diag_bundle["xgb_diag"].predict_proba(test_unseen_active[feat_cols].to_numpy(dtype=np.float64))
    seen_max_conf = np.max(xgb_test_proba, axis=1)
    unseen_max_conf = np.max(xgb_unseen_proba, axis=1)
    open_set_rows = [
        {
            "threshold": float(tau),
            "seen_rejected_pct": round(100.0 * float(np.mean(seen_max_conf < tau)), 2),
            "unseen_rejected_pct": round(100.0 * float(np.mean(unseen_max_conf < tau)), 2),
        }
        for tau in cfg["diagnosis"]["open_set_confidence_thresholds"]
    ]

    # Save best confusion matrix (pick higher Macro-F1 classifier)
    best_diag_name, best_diag_eval = (
        ("XGBoost", xgb_test_eval) if xgb_test_eval["macro_f1"] >= rf_test_eval["macro_f1"] else ("Random Forest", rf_test_eval)
    )
    cm_df = pd.DataFrame(
        best_diag_eval["confusion_matrix"],
        index=[f"true_idv_{c}" for c in seen_classes],
        columns=[f"pred_idv_{c}" for c in seen_classes],
    )
    cm_path = Path(out["confusion_matrix_parquet"])
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    cm_df.to_parquet(cm_path)

    # Strip numpy confusion_matrix before JSON serialization
    metrics = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "feature_count": len(feat_cols),
        "consecutive_samples": c_persist,
        "detection": {
            "internal_val_351_500_burden": internal_val_burden,
            "untouched_test_normal_burden": det_normal_burden,
            "seen_faults_summary": det_seen_summary,
            "unseen_faults_summary": det_unseen_summary,
        },
        "diagnosis": {
            "n_seen_classes": len(seen_classes),
            "seen_classes": seen_classes,
            "internal_blocked_val": {
                "rf": {"macro_f1": int_rf_eval["macro_f1"], "balanced_accuracy": int_rf_eval["balanced_accuracy"]},
                "xgb": {"macro_f1": int_xgb_eval["macro_f1"], "balanced_accuracy": int_xgb_eval["balanced_accuracy"]},
            },
            "test_seen": {
                "rf": {k: v for k, v in rf_test_eval.items() if k != "confusion_matrix"},
                "xgb": {k: v for k, v in xgb_test_eval.items() if k != "confusion_matrix"},
            },
            "best_classifier": best_diag_name,
            "open_set_rejection_xgb": open_set_rows,
        },
    }

    # Save fitted models & artifacts
    models_dir = Path(out["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(norm_bundle, models_dir / "normal_detectors.joblib")
    joblib.dump(sup_bin_bundle, models_dir / "supervised_binary_detectors.joblib")
    joblib.dump(diag_bundle, models_dir / "diagnosis_classifiers.joblib")

    metrics_path = Path(out["metrics_json"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    per_fault_path = Path(out["per_fault_parquet"])
    per_fault_path.parent.mkdir(parents=True, exist_ok=True)
    per_fault_df.to_parquet(per_fault_path, index=False)

    m2_metrics = json.loads(Path(inp["m2_metrics_json"]).read_text(encoding="utf-8"))
    plot_detection_tradeoff(m2_metrics, metrics["detection"], Path(out["fig_tradeoff"]))
    plot_confusion_matrix_heatmap(
        best_diag_eval["confusion_matrix"],
        seen_classes,
        best_diag_name,
        best_diag_eval["macro_f1"],
        Path(out["fig_confusion"]),
    )

    report_path = Path(out["report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_m3_report(metrics, m2_metrics, per_fault_df), encoding="utf-8")

    return {
        "metrics": metrics,
        "per_fault_df": per_fault_df,
        "metrics_path": str(metrics_path),
        "per_fault_path": str(per_fault_path),
        "confusion_matrix_path": str(cm_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 3 ML Detection & Diagnosis.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m3_ml_models.yaml"),
        help="Path to M3 YAML configuration.",
    )
    args = parser.parse_args()
    res = run_m3_pipeline(args.config)
    m = res["metrics"]
    print(f"Engineered {m['feature_count']} strictly causal features (c={m['consecutive_samples']})")
    print("Untouched Normal Test Burden (4,320 steps = 216 h):")
    for k, row in m["detection"]["untouched_test_normal_burden"]["all_untouched_normal"].items():
        print(f"  {k}: FAR={row['far_pct']:.2f}% ({row['alarm_events']} events, {row['events_per_100h']:.2f}/100h)")
    print("Seen Faults (18) Detection:", json.dumps(m["detection"]["seen_faults_summary"]))
    print("Unseen Faults (IDV 1, 8, 13) Detection:", json.dumps(m["detection"]["unseen_faults_summary"]))
    print(
        f"Diagnosis (18 classes, 14,400 test rows): "
        f"RF Macro-F1={m['diagnosis']['test_seen']['rf']['macro_f1']:.4f} (BalAcc={m['diagnosis']['test_seen']['rf']['balanced_accuracy']:.4f}) | "
        f"XGB Macro-F1={m['diagnosis']['test_seen']['xgb']['macro_f1']:.4f} (BalAcc={m['diagnosis']['test_seen']['xgb']['balanced_accuracy']:.4f})"
    )
    print(f"Open-set XGB rejection (seen vs unseen): {m['diagnosis']['open_set_rejection_xgb']}")
    print(f"Wrote: {res['metrics_path']}, {res['per_fault_path']}, {res['confusion_matrix_path']}, {res['report_path']}")


if __name__ == "__main__":
    main()
