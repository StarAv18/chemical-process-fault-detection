"""Milestone 5: Cross-Milestone Robustness Synthesis & Master Guide Compiler.

Aggregates verified metrics from M1-M4b without inventing numbers, computes fault-regime
robustness tables (Step, Random Variation, Slow Drift, Sticking/Other, Hard Masked
IDV 3/9/15, and Unseen Holdouts IDV 1/8/13), plots the master architecture comparison,
and compiles the local-only unified master reading book (reports/COMPLETE_PROJECT_GUIDE.md).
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def load_m5_config(config_path: Path) -> dict[str, Any]:
    """Load Milestone 5 YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _extract_model_row(
    milestone: str,
    model_label: str,
    regime: str,
    norm_entry: dict[str, Any],
    seen_entry: dict[str, Any],
    unseen_entry: dict[str, Any],
) -> dict[str, Any]:
    return {
        "milestone": milestone,
        "model": model_label,
        "training_regime": regime,
        "normal_far_pct": float(norm_entry["far_pct"]),
        "normal_events_per_100h": float(norm_entry["events_per_100h"]),
        "seen_runs_detected": int(seen_entry["runs_detected"]),
        "seen_total_runs": int(seen_entry["total_runs"]),
        "seen_recall_pct": float(seen_entry["mean_recall_pct"]),
        "seen_mdr_pct": float(seen_entry["mean_mdr_pct"]),
        "seen_mean_delay_min": (
            float(seen_entry["mean_delay_minutes_detected"])
            if seen_entry["mean_delay_minutes_detected"] is not None
            else None
        ),
        "unseen_runs_detected": int(unseen_entry["runs_detected"]),
        "unseen_total_runs": int(unseen_entry["total_runs"]),
        "unseen_recall_pct": float(unseen_entry["mean_recall_pct"]),
        "unseen_mdr_pct": float(unseen_entry["mean_mdr_pct"]),
        "unseen_mean_delay_min": (
            float(unseen_entry["mean_delay_minutes_detected"])
            if unseen_entry["mean_delay_minutes_detected"] is not None
            else None
        ),
    }


def build_master_comparison_table(
    m2: dict[str, Any],
    m3: dict[str, Any],
    m4: dict[str, Any],
    m4b: dict[str, Any],
) -> pd.DataFrame:
    """Assemble unified detection comparison table strictly from verified M2-M4b JSONs."""
    rows: list[dict[str, Any]] = []

    m2_norm = m2["untouched_test_normal_burden"]["all_untouched_normal"]
    for label, nk, sk in [
        ("Univariate Shewhart", "alarm_univariate_confirmed", "univariate_confirmed"),
        ("PCA Hotelling T2", "alarm_pca_t2_confirmed", "pca_t2_confirmed"),
        ("PCA Q-Stat (SPE)", "alarm_pca_q_confirmed", "pca_q_confirmed"),
        ("PCA Combined (T2 or Q)", "alarm_pca_combined_confirmed", "pca_combined_confirmed"),
    ]:
        rows.append(
            _extract_model_row(
                "M2",
                label,
                "Normal-only (52 raw)",
                m2_norm[nk],
                m2["seen_faults_summary"][sk],
                m2["unseen_faults_summary"][sk],
            )
        )

    m3_det = m3["detection"]
    m3_norm = m3_det["untouched_test_normal_burden"]["all_untouched_normal"]
    for label, regime, nk, sk in [
        ("Isolation Forest", "Normal-only (208 causal)", "alarm_iforest_confirmed", "iforest_confirmed"),
        ("One-Class SVM (RBF)", "Normal-only (208 causal)", "alarm_ocsvm_confirmed", "ocsvm_confirmed"),
        ("Random Forest (Binary)", "Supervised balanced (208 causal)", "alarm_rf_binary_confirmed", "rf_binary_confirmed"),
        ("XGBoost (Binary)", "Supervised balanced (208 causal)", "alarm_xgb_binary_confirmed", "xgb_binary_confirmed"),
    ]:
        rows.append(
            _extract_model_row(
                "M3",
                label,
                regime,
                m3_norm[nk],
                m3_det["seen_faults_summary"][sk],
                m3_det["unseen_faults_summary"][sk],
            )
        )

    m4_norm = m4["untouched_test_normal_burden"]["all_untouched_normal"]
    rows.append(
        _extract_model_row(
            "M4",
            "Temporal Autoencoder (W=20)",
            "Normal-only (1,040 window)",
            m4_norm["alarm_temporal_ae_confirmed"],
            m4["seen_faults_summary"]["temporal_ae_confirmed"],
            m4["unseen_faults_summary"]["temporal_ae_confirmed"],
        )
    )

    m4b_det = m4b["detection"]
    m4b_norm = m4b_det["untouched_test_normal_burden"]["all_untouched_normal"]
    for label, regime, nk, sk in [
        ("Stage 1: EWMA-PCA + IForest", "Normal-only (437 causal)", "alarm_stage1_iforest_confirmed", "stage1_iforest_confirmed"),
        ("Stage 2: Calibrated XGBoost", "Supervised calibrated (437 causal)", "alarm_stage2_calib_xgb_confirmed", "stage2_calib_xgb_confirmed"),
        ("Two-Stage Hybrid Gate", "Hybrid Normal+Calibrated (437 causal)", "alarm_two_stage_confirmed", "two_stage_confirmed"),
    ]:
        rows.append(
            _extract_model_row(
                "M4b",
                label,
                regime,
                m4b_norm[nk],
                m4b_det["seen_faults_summary"][sk],
                m4b_det["unseen_faults_summary"][sk],
            )
        )

    return pd.DataFrame(rows)


def compute_fault_regime_breakdown(
    m2_pf: pd.DataFrame,
    m3_pf: pd.DataFrame,
    m4b_pf: pd.DataFrame,
    regimes_cfg: dict[str, list[int]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate recall, MDR, and mean delay across fault physical regimes for key detectors."""
    detectors = [
        ("M2 PCA (T2 or Q)", m2_pf[m2_pf["detector"] == "pca_combined_confirmed"]),
        ("M3 Isolation Forest", m3_pf[m3_pf["detector"] == "iforest_confirmed"]),
        ("M3 XGBoost Binary", m3_pf[m3_pf["detector"] == "xgb_binary_confirmed"]),
        ("M4b Two-Stage Gate", m4b_pf[m4b_pf["detector"] == "two_stage_confirmed"]),
    ]

    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for regime_name, fault_ids in regimes_cfg.items():
        fset = {int(f) for f in fault_ids}
        summary[regime_name] = {}
        for det_label, df_det in detectors:
            sub = df_det[df_det["fault_id"].isin(fset)]
            delays = sub.loc[sub["detected"], "delay_minutes"].dropna()
            summary[regime_name][det_label] = {
                "n_faults": int(len(sub)),
                "runs_detected": int(sub["detected"].sum()),
                "mean_recall_pct": round(100.0 * float(sub["recall"].mean()), 2),
                "mean_mdr_pct": round(100.0 * float(sub["mdr"].mean()), 2),
                "mean_delay_min_detected": round(float(delays.mean()), 2) if not delays.empty else None,
            }
    return summary


def plot_master_architecture_comparison(
    comp_df: pd.DataFrame,
    regime_summary: dict[str, dict[str, dict[str, Any]]],
    out_path: Path,
) -> None:
    """Plot 2-panel M5 master synthesis: (A) FAR vs Recall Frontier, (B) Fault-Regime Recall."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    # Panel A: Normal FAR vs Seen Recall for key milestone systems
    selected_models = [
        ("Univariate Shewhart", "#7f7f7f"),
        ("PCA Combined (T2 or Q)", "#1f77b4"),
        ("Isolation Forest", "#2ca02c"),
        ("XGBoost (Binary)", "#d62728"),
        ("Temporal Autoencoder (W=20)", "#ff7f0e"),
        ("Two-Stage Hybrid Gate", "#9467bd"),
    ]
    sub_df = comp_df.set_index("model")
    for m_name, color in selected_models:
        row = sub_df.loc[m_name]
        far = row["normal_far_pct"]
        rec = row["seen_recall_pct"]
        axes[0].scatter(far, rec, s=160, color=color, edgecolors="black", lw=0.8, alpha=0.92)
        dx = 6 if far < 55 else -85
        dy = 6 if rec < 92 else -14
        axes[0].annotate(
            f"{row['milestone']} {m_name}\n(Unseen {row['unseen_recall_pct']:.1f}%)",
            (far, rec),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    axes[0].axvline(2.5, color="#2ca02c", ls="--", lw=1.2, label="2.5% Normal FAR Budget")
    axes[0].set_xlabel("Untouched Normal Test FAR (%, 216 h)")
    axes[0].set_ylabel("Seen-Fault Mean Recall (%, 18 Faults)")
    axes[0].set_title("A. Operational Reliability Frontier (M2 to M4b)")
    axes[0].set_xlim(-3, 75)
    axes[0].set_ylim(30, 105)
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    # Panel B: Fault-Regime Recall Comparison
    regime_keys = [
        ("step_faults", "Step\n(IDV 1-7)"),
        ("random_variation_faults", "Random Var\n(IDV 8-12)"),
        ("slow_drift_faults", "Slow Drift\n(IDV 13)"),
        ("sticking_and_other_faults", "Sticking/Other\n(IDV 14-21)"),
        ("hard_masked_faults", "Hard Masked\n(IDV 3,9,15)"),
        ("unseen_holdout_faults", "Unseen Holdout\n(IDV 1,8,13)"),
    ]
    det_bars = [
        ("M2 PCA (T2 or Q)", "#1f77b4"),
        ("M3 Isolation Forest", "#2ca02c"),
        ("M4b Two-Stage Gate", "#9467bd"),
    ]
    x = np.arange(len(regime_keys))
    w = 0.25
    for idx, (det_name, color) in enumerate(det_bars):
        vals = [regime_summary[rk][det_name]["mean_recall_pct"] for rk, _ in regime_keys]
        axes[1].bar(x + (idx - 1) * w, vals, width=w, label=det_name, color=color, alpha=0.9)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in regime_keys], fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Mean Detection Recall (%)")
    axes[1].set_title("B. Recall Across Physical Fault Regimes (Low-FAR Detectors)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def compile_complete_project_guide(
    research_report_path: Path,
    decisions_log_path: Path,
    learning_notebook_path: Path,
    glossary_path: Path,
    out_path: Path,
) -> None:
    """Compile a single self-contained local-only master reading book from M0-M5 documents."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    parts = [
        "# Complete Project 02 Guide — Physics-Informed Time-Series Learning for Fault Detection & Diagnosis in Chemical Processes",
        "",
        f"> **Compiled:** {now_iso} | **Scope:** Local-only unified reading guide combining Executive Technical Report, Architectural Decisions Log, Parallel Learning Chronicle (Chapters 0–5), and Domain Glossary.",
        "",
        "---",
        "",
        "## Part I — Technical Research Report",
        "",
        research_report_path.read_text(encoding="utf-8"),
        "",
        "---",
        "",
        "## Part II — Architectural & Scientific Decisions Log",
        "",
        decisions_log_path.read_text(encoding="utf-8"),
        "",
        "---",
        "",
        "## Part III — Parallel Master Learning Chronicle (Chapters 0–5)",
        "",
        learning_notebook_path.read_text(encoding="utf-8"),
        "",
        "---",
        "",
        "## Part IV — Domain & Machine Learning Glossary",
        "",
        glossary_path.read_text(encoding="utf-8"),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def run_m5_synthesis(config_path: Path, compile_guide: bool = True) -> dict[str, Any]:
    """Execute Milestone 5 cross-milestone synthesis, chart generation, and guide compilation."""
    cfg = load_m5_config(config_path)
    inp = cfg["inputs"]
    out = cfg["outputs"]

    m1 = json.loads(Path(inp["m1_audit_json"]).read_text(encoding="utf-8"))
    m2 = json.loads(Path(inp["m2_metrics_json"]).read_text(encoding="utf-8"))
    m3 = json.loads(Path(inp["m3_metrics_json"]).read_text(encoding="utf-8"))
    m4 = json.loads(Path(inp["m4_metrics_json"]).read_text(encoding="utf-8"))
    m4b = json.loads(Path(inp["m4b_metrics_json"]).read_text(encoding="utf-8"))

    m2_pf = pd.read_parquet(inp["m2_per_fault_parquet"])
    m3_pf = pd.read_parquet(inp["m3_per_fault_parquet"])
    m4b_pf = pd.read_parquet(inp["m4b_per_fault_parquet"])
    m4_attr = pd.read_parquet(inp["m4_attributions_parquet"])

    comp_df = build_master_comparison_table(m2, m3, m4, m4b)
    regime_summary = compute_fault_regime_breakdown(m2_pf, m3_pf, m4b_pf, cfg["fault_regimes"])

    top_attr_summary: dict[int, dict[str, Any]] = {}
    for fid, grp in m4_attr.groupby("fault_id"):
        top_ae = grp.sort_values("temporal_ae_err_share", ascending=False).iloc[0]
        top_shap = grp.sort_values("xgb_shap_share", ascending=False).iloc[0]
        top_attr_summary[int(fid)] = {
            "top_temporal_ae_var": str(top_ae["variable"]),
            "top_temporal_ae_share_pct": round(100.0 * float(top_ae["temporal_ae_err_share"]), 2),
            "top_xgb_shap_var": str(top_shap["variable"]),
            "top_xgb_shap_share_pct": round(100.0 * float(top_shap["xgb_shap_share"]), 2),
        }

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "protocol_checks_passed": bool(m1["all_checks_passed"]),
        "dataset_scope": {
            "benchmark": "braatz_tep (Mode 1 only)",
            "total_runs": int(m1["total_runs"]),
            "total_samples": int(m1["total_samples"]),
            "fault_count": 21,
            "unseen_holdout_ids": [1, 8, 13],
            "normal_test_hours": 216.0,
            "simulated_disclaimer": "Simulated closed-loop chemical process trajectories (not live plant telemetry).",
        },
        "detection_comparison": comp_df.to_dict(orient="records"),
        "diagnosis_progression": {
            "m3_rf_step": m3["diagnosis"]["test_seen"]["rf"],
            "m3_xgb_step": m3["diagnosis"]["test_seen"]["xgb"],
            "m4b_ensemble_raw_step": m4b["diagnosis"]["test_seen"]["ensemble_raw"],
            "m4b_ensemble_smoothed_w5": m4b["diagnosis"]["test_seen"]["ensemble_smoothed"],
            "m4b_run_level": m4b["diagnosis"]["test_seen"]["run_level"],
        },
        "fault_regime_breakdown": regime_summary,
        "localization_top_variables": top_attr_summary,
    }

    comp_path = Path(out["master_comparison_parquet"])
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_parquet(comp_path, index=False)

    summary_path = Path(out["robustness_summary_json"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_master_architecture_comparison(comp_df, regime_summary, Path(out["fig_master_comparison"]))

    if compile_guide:
        compile_complete_project_guide(
            research_report_path=Path(inp["research_report_md"]),
            decisions_log_path=Path(inp["decisions_log_md"]),
            learning_notebook_path=Path(inp["learning_notebook_md"]),
            glossary_path=Path(inp["glossary_md"]),
            out_path=Path(out["complete_project_guide_md"]),
        )

    return {
        "summary": summary,
        "comp_df": comp_df,
        "summary_path": str(summary_path),
        "comp_path": str(comp_path),
        "fig_path": str(out["fig_master_comparison"]),
        "guide_path": str(out["complete_project_guide_md"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 5 Robustness Synthesis & Guide Compiler.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m5_robustness_synthesis.yaml"),
        help="Path to M5 YAML configuration.",
    )
    args = parser.parse_args()
    res = run_m5_synthesis(args.config, compile_guide=True)
    df = res["comp_df"]
    print("Master Detection Comparison (M2-M4b):")
    print(df[["milestone", "model", "normal_far_pct", "normal_events_per_100h", "seen_recall_pct", "unseen_recall_pct"]].to_string(index=False))
    print("Diagnosis Progression:", json.dumps(res["summary"]["diagnosis_progression"]))
    print(f"Wrote: {res['summary_path']}, {res['comp_path']}, {res['fig_path']}, {res['guide_path']}")


if __name__ == "__main__":
    main()
