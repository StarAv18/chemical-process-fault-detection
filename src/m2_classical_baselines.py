"""Milestone 2: Classical Monitoring Baselines (Univariate Shewhart & PCA-MSPC).

Fits StandardScaler and PCA strictly on normal_train (d00, 500 samples; internal
calibration checked on d00 samples 1..350 -> 351..500), computes Hotelling's T^2
and Squared Prediction Error (Q / SPE) with statistical control limits, evaluates
untouched test normal FAR (sample % & events/100h), detection rate, MDR, and
detection delay from sample 161 across seen vs unseen (IDV 1, 8, 13) faults.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import tempfile
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig_project02"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import yaml

from src.m1_build_protocol import FEATURE_COLUMNS


def load_m2_config(config_path: Path) -> dict[str, Any]:
    """Load Milestone 2 YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fit_normal_scaler_and_pca(
    df_normal: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLUMNS,
    variance_threshold: float = 0.90,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Fit StandardScaler and PCA strictly on normal training rows and compute T^2 / Q limits."""
    if df_normal.empty:
        raise ValueError("Cannot fit scaler/PCA on empty normal DataFrame.")
    if "split_origin" in df_normal.columns and (df_normal["split_origin"] == "test_file").any():
        raise RuntimeError("Leakage guard triggered: test_file rows passed into fit_normal_scaler_and_pca!")
    if "fault_id" in df_normal.columns and (df_normal["fault_id"] != 0).any():
        raise RuntimeError("Leakage guard triggered: faulty rows passed into fit_normal_scaler_and_pca!")

    X_raw = df_normal[feature_cols].to_numpy(dtype=np.float64)
    n_samples, n_features = X_raw.shape

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Fit full PCA first to capture both retained and residual eigenvalues cleanly
    pca_full = PCA(n_components=None, svd_solver="full", random_state=42)
    pca_full.fit(X_scaled)

    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cum_var, variance_threshold) + 1)
    n_components = max(1, min(n_components, n_features - 1))

    eigvals_all = pca_full.explained_variance_
    eigvals_k = eigvals_all[:n_components]
    eigvals_res = eigvals_all[n_components:]
    loadings_k = pca_full.components_[:n_components, :].T  # shape (p, k)

    # Hotelling's T^2 F-distribution limit: k*(n^2 - 1) / (n*(n - k)) * F_{alpha}(k, n - k)
    f_crit = float(stats.f.ppf(1.0 - alpha, n_components, max(1, n_samples - n_components)))
    t2_limit = float(
        (n_components * (n_samples ** 2 - 1))
        / (n_samples * max(1, n_samples - n_components))
        * f_crit
    )

    # Jackson-Mudholkar (1979) Q / SPE statistical limit from residual eigenvalues
    theta1 = float(np.sum(eigvals_res))
    theta2 = float(np.sum(eigvals_res ** 2))
    theta3 = float(np.sum(eigvals_res ** 3))
    if theta1 <= 1e-12 or theta2 <= 1e-12:
        q_limit = float("inf")
    else:
        h0 = 1.0 - (2.0 * theta1 * theta3) / (3.0 * (theta2 ** 2))
        h0_safe = h0 if abs(h0) > 1e-6 else 1e-6
        c_alpha = float(stats.norm.ppf(1.0 - alpha))
        term = (
            (c_alpha * np.sqrt(2.0 * theta2 * (h0_safe ** 2))) / theta1
            + 1.0
            + (theta2 * h0_safe * (h0_safe - 1.0)) / (theta1 ** 2)
        )
        q_limit = float(theta1 * (max(term, 1e-12) ** (1.0 / h0_safe)))

    return {
        "scaler": scaler,
        "pca_full": pca_full,
        "feature_cols": list(feature_cols),
        "n_fit_samples": n_samples,
        "n_components": n_components,
        "explained_variance_ratio_cum": float(cum_var[n_components - 1]),
        "loadings_k": loadings_k,
        "eigvals_k": eigvals_k,
        "t2_limit": t2_limit,
        "q_limit": q_limit,
        "alpha": float(alpha),
    }


def compute_pca_statistics(
    X_raw: np.ndarray,
    model_bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute standardized matrix Z, Hotelling's T^2, and Q (SPE) residual norm squared."""
    Z = model_bundle["scaler"].transform(X_raw)
    P = model_bundle["loadings_k"]         # (p, k)
    eigvals_k = model_bundle["eigvals_k"]  # (k,)

    scores = Z @ P                         # (N, k)
    t2 = np.sum((scores ** 2) / eigvals_k, axis=1)

    Z_hat = scores @ P.T                   # (N, p)
    residuals = Z - Z_hat                  # e(t) = x(t) - x_hat(t) in standardized space
    q_spe = np.sum(residuals ** 2, axis=1)
    return Z, t2, q_spe


def apply_persistence_filter(raw_flags: np.ndarray, consecutive_samples: int = 3) -> np.ndarray:
    """Confirm an alarm at step t only if raw_flags[t-c+1 .. t] are all True (causal)."""
    flags = np.asarray(raw_flags, dtype=bool)
    if consecutive_samples <= 1:
        return flags.copy()
    n = len(flags)
    confirmed = np.zeros(n, dtype=bool)
    streak = 0
    for idx in range(n):
        if flags[idx]:
            streak += 1
            if streak >= consecutive_samples:
                confirmed[idx] = True
        else:
            streak = 0
    return confirmed


def count_alarm_events(alarm_flags: np.ndarray) -> int:
    """Count contiguous alarm episodes (rising edges of True sequences)."""
    flags = np.asarray(alarm_flags, dtype=bool)
    if flags.size == 0:
        return 0
    prev = np.concatenate(([False], flags[:-1]))
    return int(np.sum(flags & (~prev)))


def univariate_shewhart_flags(
    Z: np.ndarray,
    z_threshold: float = 3.0,
    min_violating_vars: int = 2,
    consecutive_samples: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Shewhart |z| > k_sigma rule across variables with causal persistence."""
    n_violating = np.sum(np.abs(Z) > z_threshold, axis=1)
    raw_alarm = n_violating >= min_violating_vars
    confirmed_alarm = apply_persistence_filter(raw_alarm, consecutive_samples=consecutive_samples)
    return n_violating, raw_alarm, confirmed_alarm


def score_trajectory_run(
    run_df: pd.DataFrame,
    model_bundle: dict[str, Any],
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Score a single run_df chronologically using all M2 classical detectors."""
    grp = run_df.sort_values("sample_idx").reset_index(drop=True)
    X_raw = grp[model_bundle["feature_cols"]].to_numpy(dtype=np.float64)
    Z, t2, q_spe = compute_pca_statistics(X_raw, model_bundle)

    uni_cfg = cfg["univariate_shewhart"]
    pca_cfg = cfg["pca_mspc"]
    c_pca = int(pca_cfg["consecutive_samples"])

    n_viol, uni_raw, uni_conf = univariate_shewhart_flags(
        Z,
        z_threshold=float(uni_cfg["z_threshold"]),
        min_violating_vars=int(uni_cfg["min_violating_vars"]),
        consecutive_samples=int(uni_cfg["consecutive_samples"]),
    )

    t2_raw = t2 > model_bundle["t2_limit"]
    q_raw = q_spe > model_bundle["q_limit"]
    t2_or_q_raw = t2_raw | q_raw

    out = grp[["run_id", "fault_id", "sample_idx", "time_minutes", "is_fault_active", "is_unseen_fault_holdout", "evaluation_role"]].copy()
    out["n_vars_exceeding"] = n_viol
    out["t2_score"] = t2
    out["q_score"] = q_spe
    out["alarm_univariate_raw"] = uni_raw
    out["alarm_univariate_confirmed"] = uni_conf
    out["alarm_pca_t2_raw"] = t2_raw
    out["alarm_pca_t2_confirmed"] = apply_persistence_filter(t2_raw, consecutive_samples=c_pca)
    out["alarm_pca_q_raw"] = q_raw
    out["alarm_pca_q_confirmed"] = apply_persistence_filter(q_raw, consecutive_samples=c_pca)
    out["alarm_pca_combined_raw"] = t2_or_q_raw
    out["alarm_pca_combined_confirmed"] = apply_persistence_filter(t2_or_q_raw, consecutive_samples=c_pca)
    return out


def compute_run_detection_delay(
    scored_run: pd.DataFrame,
    alarm_col: str,
    onset_sample_1based: int = 161,
    sampling_minutes: float = 3.0,
) -> dict[str, Any]:
    """Compute exact detection delay anchored at onset_sample_1based (161) for a faulty test run."""
    fault_part = scored_run[scored_run["sample_idx"] >= onset_sample_1based]
    pre_part = scored_run[scored_run["sample_idx"] < onset_sample_1based]

    pre_alarms = pre_part[alarm_col].to_numpy(dtype=bool)
    post_alarms = fault_part[alarm_col].to_numpy(dtype=bool)
    post_samples = fault_part["sample_idx"].to_numpy(dtype=np.int64)

    pre_far = float(np.mean(pre_alarms)) if pre_alarms.size else 0.0
    pre_events = count_alarm_events(pre_alarms)
    recall = float(np.mean(post_alarms)) if post_alarms.size else 0.0
    mdr = 1.0 - recall

    hit_idx = np.flatnonzero(post_alarms)
    if hit_idx.size > 0:
        first_alarm_sample = int(post_samples[hit_idx[0]])
        delay_samples = int(first_alarm_sample - onset_sample_1based)
        delay_minutes = float(delay_samples * sampling_minutes)
        detected = True
    else:
        first_alarm_sample = None
        delay_samples = None
        delay_minutes = None
        detected = False

    return {
        "detected": detected,
        "first_alarm_sample": first_alarm_sample,
        "delay_samples": delay_samples,
        "delay_minutes": delay_minutes,
        "recall": recall,
        "mdr": mdr,
        "pre_onset_far": pre_far,
        "pre_onset_events": pre_events,
    }


def _evaluate_normal_burden(
    scored_segments: list[pd.DataFrame],
    alarm_cols: list[str],
    sampling_minutes: float,
) -> dict[str, dict[str, Any]]:
    total_samples = int(sum(len(seg) for seg in scored_segments))
    operating_hours = total_samples * sampling_minutes / 60.0
    summary: dict[str, dict[str, Any]] = {}
    for col in alarm_cols:
        n_alarm_samples = int(sum(int(seg[col].sum()) for seg in scored_segments))
        n_events = int(sum(count_alarm_events(seg[col].to_numpy(dtype=bool)) for seg in scored_segments))
        summary[col] = {
            "total_samples": total_samples,
            "operating_hours": round(operating_hours, 2),
            "alarm_samples": n_alarm_samples,
            "far_pct": round((100.0 * n_alarm_samples / total_samples) if total_samples else 0.0, 4),
            "alarm_events": n_events,
            "events_per_100h": round((100.0 * n_events / operating_hours) if operating_hours > 0 else 0.0, 4),
        }
    return summary


def _aggregate_fault_group(per_fault_df: pd.DataFrame, detector_names: list[str]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for det in detector_names:
        sub = per_fault_df[per_fault_df["detector"] == det]
        detected_runs = int(sub["detected"].sum())
        total_runs = int(len(sub))
        delays = sub.loc[sub["detected"], "delay_samples"].dropna()
        summary[det] = {
            "runs_detected": detected_runs,
            "total_runs": total_runs,
            "run_detection_rate_pct": round(100.0 * detected_runs / total_runs, 2) if total_runs else 0.0,
            "mean_recall_pct": round(100.0 * float(sub["recall"].mean()), 2) if total_runs else 0.0,
            "mean_mdr_pct": round(100.0 * float(sub["mdr"].mean()), 2) if total_runs else 0.0,
            "median_delay_samples_detected": round(float(delays.median()), 2) if not delays.empty else None,
            "mean_delay_samples_detected": round(float(delays.mean()), 2) if not delays.empty else None,
            "mean_delay_minutes_detected": round(float(delays.mean() * 3.0), 2) if not delays.empty else None,
        }
    return summary


def plot_normal_t2_q_trajectory(
    scored_d00_te: pd.DataFrame,
    model_bundle: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot PCA T^2 and Q/SPE trajectories on untouched normal d00_te against control limits."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    t = scored_d00_te["time_minutes"].to_numpy() / 60.0
    axes[0].plot(t, scored_d00_te["t2_score"], color="#1f77b4", lw=1.0, label="Hotelling's $T^2$")
    axes[0].axhline(model_bundle["t2_limit"], color="#d62728", ls="--", lw=1.3, label=f"$T^2_{{0.01}}$ = {model_bundle['t2_limit']:.2f}")
    axes[0].set_ylabel("Hotelling's $T^2$")
    axes[0].set_title("Untouched Normal Test Run (d00_te, 48 h): PCA $T^2$ and $Q$ Control Charts")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(t, scored_d00_te["q_score"], color="#2ca02c", lw=1.0, label="Q-statistic (SPE)")
    axes[1].axhline(model_bundle["q_limit"], color="#d62728", ls="--", lw=1.3, label=f"$Q_{{0.01}}$ = {model_bundle['q_limit']:.2f}")
    axes[1].set_ylabel("$Q$ (SPE)")
    axes[1].set_xlabel("Simulation Time (hours)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_per_fault_detection_delay(per_fault_df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-fault detection delay (samples after sample 161) comparing Univariate vs PCA."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    detectors = [
        ("univariate_confirmed", "Univariate Shewhart (confirmed)", "#7f7f7f"),
        ("pca_t2_confirmed", "PCA $T^2$ (confirmed)", "#1f77b4"),
        ("pca_q_confirmed", "PCA $Q$/SPE (confirmed)", "#2ca02c"),
        ("pca_combined_confirmed", "PCA $T^2$ or $Q$ (confirmed)", "#ff7f0e"),
    ]
    fault_ids = sorted(per_fault_df["fault_id"].unique())
    x = np.arange(len(fault_ids))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 5.5))
    for i, (det_key, label, color) in enumerate(detectors):
        sub = per_fault_df[per_fault_df["detector"] == det_key].set_index("fault_id")
        vals = [
            float(sub.loc[fid, "delay_samples"]) if pd.notna(sub.loc[fid, "delay_samples"]) else 800.0
            for fid in fault_ids
        ]
        ax.bar(x + (i - 1.5) * width, vals, width=width, label=label, color=color, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"IDV {fid}{'*' if fid in {1, 8, 13} else ''}" for fid in fault_ids], rotation=35, ha="right")
    ax.set_ylabel("Detection Delay (samples after onset; 800 = undetected)")
    ax.set_title("Per-Fault Detection Delay Across IDV 1–21 (* = Unseen-Fault Holdout)")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def render_m2_report(metrics: dict[str, Any], per_fault_df: pd.DataFrame) -> str:
    """Render reports/m2_classical_baselines_report.md with verified metrics."""
    cal = metrics["calibration_on_normal_train"]
    norm = metrics["untouched_test_normal_burden"]
    seen = metrics["seen_faults_summary"]
    unseen = metrics["unseen_faults_summary"]

    lines: list[str] = [
        "# Milestone 2 Report — Classical Statistical Process Monitoring Baselines",
        "",
        f"- **Generated:** {metrics['generated_utc']}",
        f"- **Scaler & PCA Fit Scope:** Strictly `{cal['fit_role']}` (`{cal['n_fit_samples']}` samples of `d00`, zero test/fault leakage)",
        f"- **PCA Retained Components:** `{cal['n_components']}` / `52` PCs explaining `{cal['explained_variance_ratio_cum']:.2%}` variance",
        f"- **Control Limits (`alpha = {cal['alpha']}`):** $T^2_{{0.01}}$ = `{cal['t2_limit']:.3f}`, $Q_{{0.01}}$ = `{cal['q_limit']:.3f}`",
        f"- **Event Confirmation Rule:** `{cal['persistence_rule']}`",
        "",
        "## 1. Internal Normal Calibration (`d00`: Fit `1..350` -> Val `351..500`)",
        "",
        "| Detector | Val `351..500` FAR (%) | Val Events / 100 h |",
        "|---|---:|---:|",
    ]
    for col, stats_row in cal["internal_val_351_500_burden"].items():
        lines.append(f"| `{col}` | {stats_row['far_pct']:.2f}% | {stats_row['events_per_100h']:.2f} |")

    lines.extend(
        [
            "",
            "## 2. Untouched Normal False-Alarm Burden (`d00_te` + Pre-Fault `1..160`)",
            "",
            "| Detector | `d00_te` FAR (%) | `d00_te` Events/100h | All Normal Test (`4,320` steps) FAR (%) | All Normal Test Events/100h |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for col in norm["d00_te_only"]:
        r1 = norm["d00_te_only"][col]
        r2 = norm["all_untouched_normal"][col]
        lines.append(
            f"| `{col}` | {r1['far_pct']:.2f}% | {r1['events_per_100h']:.2f} | {r2['far_pct']:.2f}% | {r2['events_per_100h']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Fault Detection Performance: Seen (`18` faults) vs. Unseen (`IDV [1, 8, 13]`)",
            "",
            "| Group | Detector | Runs Detected | Mean Recall (%) | Mean MDR (%) | Mean Delay (samples / min) |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for grp_label, grp_dict in [("Seen Faults (18)", seen), ("Unseen Holdouts (1, 8, 13)", unseen)]:
        for det, drow in grp_dict.items():
            delay_str = (
                f"{drow['mean_delay_samples_detected']:.1f} / {drow['mean_delay_minutes_detected']:.1f} min"
                if drow["mean_delay_samples_detected"] is not None
                else "Undetected"
            )
            lines.append(
                f"| {grp_label} | `{det}` | {drow['runs_detected']}/{drow['total_runs']} | {drow['mean_recall_pct']:.2f}% | {drow['mean_mdr_pct']:.2f}% | {delay_str} |"
            )

    lines.extend(
        [
            "",
            "## 4. Per-Fault Breakdown (`pca_combined_confirmed` vs. `univariate_confirmed`)",
            "",
            "| Fault ID | Unseen Holdout | Univariate Delay (steps) | Univariate MDR (%) | PCA $T^2 \\lor Q$ Delay (steps) | PCA $T^2 \\lor Q$ MDR (%) | PCA $T^2 \\lor Q$ Recall (%) |",
            "|---:|:---:|---:|---:|---:|---:|---:|",
        ]
    )
    uni_sub = per_fault_df[per_fault_df["detector"] == "univariate_confirmed"].set_index("fault_id")
    pca_sub = per_fault_df[per_fault_df["detector"] == "pca_combined_confirmed"].set_index("fault_id")
    for fid in sorted(pca_sub.index):
        u = uni_sub.loc[fid]
        p = pca_sub.loc[fid]
        u_del = f"{int(u['delay_samples'])}" if pd.notna(u["delay_samples"]) else "Undetected"
        p_del = f"{int(p['delay_samples'])}" if pd.notna(p["delay_samples"]) else "Undetected"
        holdout_tag = "Yes" if bool(p["is_unseen_fault_holdout"]) else "No"
        lines.append(
            f"| `IDV {fid}` | {holdout_tag} | {u_del} | {100.0 * u['mdr']:.2f}% | {p_del} | {100.0 * p['mdr']:.2f}% | {100.0 * p['recall']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 5. Hard / Subtle Fault Spotlight (`IDV 3`, `IDV 9`, `IDV 15`)",
            "",
            "In TEP literature, `IDV 3` (D feed temperature step), `IDV 9` (D feed temperature random variation), and `IDV 15` (condenser cooling water valve sticking) are notoriously subtle in static single-snapshot projections because closed-loop controllers compensate rapidly without large steady-state mean shifts:",
            "",
        ]
    )
    for hard_fid in [3, 9, 15]:
        p = pca_sub.loc[hard_fid]
        u = uni_sub.loc[hard_fid]
        lines.append(
            f"- **IDV {hard_fid}:** PCA $T^2 \\lor Q$ recall = `{100.0 * p['recall']:.2f}%` (MDR `{100.0 * p['mdr']:.2f}%`, delay = `{p['delay_samples']}` steps), Univariate recall = `{100.0 * u['recall']:.2f}%` (MDR `{100.0 * u['mdr']:.2f}%`)."
        )

    lines.extend(
        [
            "",
            "## 6. Diagnostic Figures",
            "",
            "- [m2_normal_pca_t2_q_trajectory.png](figures/m2_normal_pca_t2_q_trajectory.png)",
            "- [m2_per_fault_detection_delay.png](figures/m2_per_fault_detection_delay.png)",
        ]
    )
    return "\n".join(lines) + "\n"


def run_m2_baselines(config_path: Path) -> dict[str, Any]:
    """Execute Milestone 2 classical baseline fitting, calibration, evaluation, and exports."""
    cfg = load_m2_config(config_path)
    inp = cfg["input"]
    out = cfg["outputs"]
    sampling_min = float(inp["sampling_minutes"])
    onset_sample = int(inp["test_fault_onset_sample_1based"])

    traj = pd.read_parquet(inp["trajectories_parquet"])
    normal_train_df = traj[traj["evaluation_role"] == inp["normal_train_role"]].sort_values("sample_idx")

    # 1. Internal calibration verification strictly inside normal_train (fit 1..350 -> val 351..500)
    internal_fit_df = normal_train_df[normal_train_df["sub_segment_role"] == inp["normal_internal_fit_subrole"]]
    internal_val_df = normal_train_df[normal_train_df["sub_segment_role"] == inp["normal_internal_val_subrole"]]
    internal_bundle = fit_normal_scaler_and_pca(
        internal_fit_df,
        FEATURE_COLUMNS,
        variance_threshold=float(cfg["pca_mspc"]["variance_threshold"]),
        alpha=float(cfg["pca_mspc"]["alpha"]),
    )
    scored_internal_val = score_trajectory_run(internal_val_df, internal_bundle, cfg)

    alarm_cols = [
        "alarm_univariate_raw",
        "alarm_univariate_confirmed",
        "alarm_pca_t2_raw",
        "alarm_pca_t2_confirmed",
        "alarm_pca_q_raw",
        "alarm_pca_q_confirmed",
        "alarm_pca_combined_raw",
        "alarm_pca_combined_confirmed",
    ]
    internal_val_burden = _evaluate_normal_burden([scored_internal_val], alarm_cols, sampling_min)

    # 2. Final M2 scaler & PCA fit strictly on full normal_train (d00, 500 samples)
    final_bundle = fit_normal_scaler_and_pca(
        normal_train_df,
        FEATURE_COLUMNS,
        variance_threshold=float(cfg["pca_mspc"]["variance_threshold"]),
        alpha=float(cfg["pca_mspc"]["alpha"]),
    )

    # 3. Evaluate on untouched test trajectories (d00_te + d01_te..d21_te)
    test_df = traj[traj["split_origin"] == "test_file"]
    scored_by_run: dict[str, pd.DataFrame] = {}
    for run_id, grp in test_df.groupby("run_id", sort=True):
        scored_by_run[str(run_id)] = score_trajectory_run(grp, final_bundle, cfg)

    d00_te_scored = scored_by_run["test_f00"]
    prefault_segments = [
        sc[sc["sample_idx"] < onset_sample]
        for rid, sc in scored_by_run.items()
        if rid != "test_f00"
    ]
    all_normal_test_segments = [d00_te_scored] + prefault_segments

    normal_burden = {
        "d00_te_only": _evaluate_normal_burden([d00_te_scored], alarm_cols, sampling_min),
        "prefault_1_160_only": _evaluate_normal_burden(prefault_segments, alarm_cols, sampling_min),
        "all_untouched_normal": _evaluate_normal_burden(all_normal_test_segments, alarm_cols, sampling_min),
    }

    # 4. Per-fault detection & delay across all 21 faulty test runs
    detectors_map = {
        "univariate_raw": "alarm_univariate_raw",
        "univariate_confirmed": "alarm_univariate_confirmed",
        "pca_t2_raw": "alarm_pca_t2_raw",
        "pca_t2_confirmed": "alarm_pca_t2_confirmed",
        "pca_q_raw": "alarm_pca_q_raw",
        "pca_q_confirmed": "alarm_pca_q_confirmed",
        "pca_combined_raw": "alarm_pca_combined_raw",
        "pca_combined_confirmed": "alarm_pca_combined_confirmed",
    }
    per_fault_rows: list[dict[str, Any]] = []
    for fid in range(1, 22):
        rid = f"test_f{fid:02d}"
        sc = scored_by_run[rid]
        is_unseen = bool(sc["is_unseen_fault_holdout"].iloc[0])
        for det_name, alarm_col in detectors_map.items():
            res = compute_run_detection_delay(sc, alarm_col, onset_sample_1based=onset_sample, sampling_minutes=sampling_min)
            per_fault_rows.append(
                {
                    "run_id": rid,
                    "fault_id": fid,
                    "is_unseen_fault_holdout": is_unseen,
                    "detector": det_name,
                    **res,
                }
            )
    per_fault_df = pd.DataFrame(per_fault_rows)

    key_detectors = [
        "univariate_confirmed",
        "pca_t2_confirmed",
        "pca_q_confirmed",
        "pca_combined_confirmed",
    ]
    seen_summary = _aggregate_fault_group(per_fault_df[~per_fault_df["is_unseen_fault_holdout"]], key_detectors)
    unseen_summary = _aggregate_fault_group(per_fault_df[per_fault_df["is_unseen_fault_holdout"]], key_detectors)

    metrics = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "calibration_on_normal_train": {
            "fit_role": inp["normal_train_role"],
            "n_fit_samples": final_bundle["n_fit_samples"],
            "n_components": final_bundle["n_components"],
            "explained_variance_ratio_cum": round(final_bundle["explained_variance_ratio_cum"], 6),
            "alpha": final_bundle["alpha"],
            "t2_limit": round(final_bundle["t2_limit"], 6),
            "q_limit": round(final_bundle["q_limit"], 6),
            "persistence_rule": (
                f"Univariate: >= {cfg['univariate_shewhart']['min_violating_vars']} vars > +/-{cfg['univariate_shewhart']['z_threshold']} sigma "
                f"for {cfg['univariate_shewhart']['consecutive_samples']} consecutive steps; "
                f"PCA: > limit for {cfg['pca_mspc']['consecutive_samples']} consecutive steps"
            ),
            "internal_val_351_500_burden": internal_val_burden,
        },
        "untouched_test_normal_burden": normal_burden,
        "seen_faults_summary": seen_summary,
        "unseen_faults_summary": unseen_summary,
    }

    # Save artifacts
    models_dir = Path(out["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_bundle["scaler"], models_dir / "scaler.joblib")
    joblib.dump(final_bundle["pca_full"], models_dir / "pca_model.joblib")
    (models_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "n_components": final_bundle["n_components"],
                "t2_limit": final_bundle["t2_limit"],
                "q_limit": final_bundle["q_limit"],
                "alpha": final_bundle["alpha"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics_path = Path(out["metrics_json"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    per_fault_path = Path(out["per_fault_parquet"])
    per_fault_path.parent.mkdir(parents=True, exist_ok=True)
    per_fault_df.to_parquet(per_fault_path, index=False)

    plot_normal_t2_q_trajectory(d00_te_scored, final_bundle, Path(out["fig_normal_t2_q"]))
    plot_per_fault_detection_delay(per_fault_df, Path(out["fig_delay_comparison"]))

    report_path = Path(out["report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_m2_report(metrics, per_fault_df), encoding="utf-8")

    return {
        "metrics": metrics,
        "per_fault_df": per_fault_df,
        "metrics_path": str(metrics_path),
        "per_fault_path": str(per_fault_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 2 Classical Monitoring Baselines.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m2_classical_baselines.yaml"),
        help="Path to M2 YAML configuration.",
    )
    args = parser.parse_args()
    res = run_m2_baselines(args.config)
    m = res["metrics"]
    cal = m["calibration_on_normal_train"]
    print(
        f"Fitted strictly on {cal['fit_role']} ({cal['n_fit_samples']} rows): "
        f"k={cal['n_components']} PCs ({cal['explained_variance_ratio_cum']:.2%}), "
        f"T2_limit={cal['t2_limit']:.3f}, Q_limit={cal['q_limit']:.3f}"
    )
    print("Untouched all-normal test burden (4,320 samples = 216.0 h):")
    for col, row in m["untouched_test_normal_burden"]["all_untouched_normal"].items():
        if col.endswith("_confirmed"):
            print(f"  {col}: FAR={row['far_pct']:.2f}% ({row['alarm_events']} events, {row['events_per_100h']:.2f} events/100h)")
    print("Seen faults (18) summary:", json.dumps(m["seen_faults_summary"]))
    print("Unseen faults (IDV 1, 8, 13) summary:", json.dumps(m["unseen_faults_summary"]))
    print(f"Wrote: {res['metrics_path']}, {res['per_fault_path']}, {res['report_path']}")


if __name__ == "__main__":
    main()
