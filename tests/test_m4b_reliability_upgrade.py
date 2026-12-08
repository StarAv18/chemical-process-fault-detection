"""Unit & integration tests for Milestone 4b EWMA, physical differentials, calibration, and smoothing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.m1_build_protocol import FEATURE_COLUMNS
from src.m4b_reliability_upgrade import (
    causal_smooth_probabilities,
    compute_multiclass_brier_and_ece,
    engineer_m4b_features,
    load_m4b_config,
)


def _toy_m4b_df(n_steps: int = 15) -> pd.DataFrame:
    rows = []
    for rid, val in [("run_a", 10.0), ("run_b", 200.0)]:
        d: dict[str, object] = {
            "run_id": [rid] * n_steps,
            "sample_idx": np.arange(1, n_steps + 1),
        }
        for c in FEATURE_COLUMNS:
            d[c] = np.full(n_steps, val, dtype=float)
        # Differentiate specific physical sensors for exact formula checks
        d["xmeas_7"] = np.full(n_steps, val + 50.0)
        d["xmeas_13"] = np.full(n_steps, val + 20.0)
        d["xmeas_9"] = np.full(n_steps, val + 100.0)
        d["xmeas_21"] = np.full(n_steps, val + 80.0)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def test_m4b_config_load() -> None:
    cfg = load_m4b_config(Path("configs/m4b_reliability_upgrade.yaml"))
    assert cfg["milestone"] == "M4b"
    assert cfg["features"]["ewma_span"] == 15
    assert cfg["diagnosis_ensemble"]["causal_prob_smooth_window"] == 5


def test_m4b_ewma_and_physical_features_zero_leakage() -> None:
    df = _toy_m4b_df(n_steps=15)
    feat_df, feat_names = engineer_m4b_features(df)
    # 52*8 (raw + diff1 + rmean10/rstd10 + rmean20/rstd20 + ewma15 + ewma15_dev) + 7*3 = 437 features
    assert len(feat_names) == 437

    # Physical differential exactness
    row_a = feat_df[(feat_df["run_id"] == "run_a") & (feat_df["sample_idx"] == 5)].iloc[0]
    assert row_a["phys_dp_reactor_sep"] == 30.0
    assert row_a["phys_dt_reactor_cw"] == 20.0

    # Zero cross-run bleed at run_b sample 1
    row_b1 = feat_df[(feat_df["run_id"] == "run_b") & (feat_df["sample_idx"] == 1)].iloc[0]
    assert row_b1["xmeas_1_diff1"] == 0.0
    assert row_b1["xmeas_1_ewma15"] == 200.0

    # Future-invariance check at sample 5 when samples >= 6 are mutated
    df_mut = df.copy()
    df_mut.loc[(df_mut["run_id"] == "run_a") & (df_mut["sample_idx"] >= 6), "xmeas_7"] = 99999.0
    feat_mut, _ = engineer_m4b_features(df_mut)
    orig_5 = feat_df[(feat_df["run_id"] == "run_a") & (feat_df["sample_idx"] == 5)][feat_names].to_numpy()
    mut_5 = feat_mut[(feat_mut["run_id"] == "run_a") & (feat_mut["sample_idx"] == 5)][feat_names].to_numpy()
    np.testing.assert_allclose(orig_5, mut_5, rtol=1e-12, atol=1e-12)


def test_causal_prob_smoothing_and_brier_ece() -> None:
    meta = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r1", "r2", "r2"],
            "sample_idx": [1, 2, 3, 1, 2],
        }
    )
    probs = np.array(
        [
            [0.8, 0.2],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
            [0.1, 0.9],
        ]
    )
    sm = causal_smooth_probabilities(meta, probs, window=2)
    # r1 step 3 smooths (0.8+0.2)/2=0.5; r2 step 1 stays [0.1, 0.9] (no bleed from r1)
    np.testing.assert_allclose(sm[2], [0.5, 0.5])
    np.testing.assert_allclose(sm[3], [0.1, 0.9])

    y_true = np.array([2, 2, 4, 4, 4])
    brier, ece = compute_multiclass_brier_and_ece(y_true, probs, classes=[2, 4], n_bins=5)
    assert 0.0 <= brier <= 2.0
    assert 0.0 <= ece <= 1.0
