"""Unit & integration tests for Milestone 5 robustness synthesis and master guide compilation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.m5_robustness_synthesis import (
    build_master_comparison_table,
    compute_fault_regime_breakdown,
    load_m5_config,
)


def test_m5_config_load_covers_all_21_faults() -> None:
    cfg = load_m5_config(Path("configs/m5_robustness_synthesis.yaml"))
    assert cfg["milestone"] == "M5"
    reg = cfg["fault_regimes"]
    union_main = set(
        reg["step_faults"]
        + reg["random_variation_faults"]
        + reg["slow_drift_faults"]
        + reg["sticking_and_other_faults"]
    )
    assert union_main == set(range(1, 22))
    assert set(reg["hard_masked_faults"]) == {3, 9, 15}
    assert set(reg["unseen_holdout_faults"]) == {1, 8, 13}


def test_master_comparison_table_and_regime_breakdown_consistency() -> None:
    cfg = load_m5_config(Path("configs/m5_robustness_synthesis.yaml"))
    inp = cfg["inputs"]

    m2 = json.loads(Path(inp["m2_metrics_json"]).read_text(encoding="utf-8"))
    m3 = json.loads(Path(inp["m3_metrics_json"]).read_text(encoding="utf-8"))
    m4 = json.loads(Path(inp["m4_metrics_json"]).read_text(encoding="utf-8"))
    m4b = json.loads(Path(inp["m4b_metrics_json"]).read_text(encoding="utf-8"))

    comp_df = build_master_comparison_table(m2, m3, m4, m4b)
    assert len(comp_df) == 12
    assert set(comp_df["milestone"]) == {"M2", "M3", "M4", "M4b"}
    # Exact consistency check on M4b Two-Stage Hybrid Gate
    ts = comp_df[comp_df["model"] == "Two-Stage Hybrid Gate"].iloc[0]
    assert ts["normal_far_pct"] == 2.5463
    assert ts["seen_recall_pct"] == 69.2
    assert ts["unseen_recall_pct"] == 97.08

    m2_pf = pd.read_parquet(inp["m2_per_fault_parquet"])
    m3_pf = pd.read_parquet(inp["m3_per_fault_parquet"])
    m4b_pf = pd.read_parquet(inp["m4b_per_fault_parquet"])
    reg_sum = compute_fault_regime_breakdown(m2_pf, m3_pf, m4b_pf, cfg["fault_regimes"])
    assert reg_sum["hard_masked_faults"]["M2 PCA (T2 or Q)"]["n_faults"] == 3
    assert reg_sum["unseen_holdout_faults"]["M4b Two-Stage Gate"]["n_faults"] == 3


def test_m5_outputs_and_master_guide_regenerated() -> None:
    from src.m5_robustness_synthesis import run_m5_synthesis

    res = run_m5_synthesis(Path("configs/m5_robustness_synthesis.yaml"), compile_guide=True)
    assert Path(res["summary_path"]).exists()
    assert Path(res["comp_path"]).exists()
    assert Path(res["fig_path"]).exists()
    guide_text = Path(res["guide_path"]).read_text(encoding="utf-8")
    assert "Chapter 5" in guide_text
    assert "Part IV — Domain & Machine Learning Glossary" in guide_text

