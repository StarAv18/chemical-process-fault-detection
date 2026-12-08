"""Unit & integration tests for Milestone 3 causal features, isolation, and ML metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.m1_build_protocol import FEATURE_COLUMNS
from src.m3_ml_detection_diagnosis import (
    engineer_causal_features,
    evaluate_diagnosis_predictions,
    fit_diagnosis_classifiers,
    fit_normal_only_detectors,
    fit_supervised_binary_detectors,
    load_m3_config,
)


def _toy_runs(n_steps: int = 12) -> pd.DataFrame:
    cols = FEATURE_COLUMNS[:4]
    r1 = pd.DataFrame(
        {
            "run_id": ["run_a"] * n_steps,
            "sample_idx": np.arange(1, n_steps + 1),
            "split_origin": ["train_file"] * n_steps,
            "fault_id": [0] * n_steps,
            "is_unseen_fault_holdout": [False] * n_steps,
            "y_detect": [0] * n_steps,
            "y_diag": [0] * n_steps,
            cols[0]: np.arange(n_steps, dtype=float),
            cols[1]: np.ones(n_steps, dtype=float) * 10.0,
            cols[2]: np.arange(n_steps, dtype=float) * 2.0,
            cols[3]: np.zeros(n_steps, dtype=float),
        }
    )
    # Run B jumps to 1000.0 at sample 1 -> diff1 at sample 1 must be 0.0 (no cross-run bleed!)
    r2 = pd.DataFrame(
        {
            "run_id": ["run_b"] * n_steps,
            "sample_idx": np.arange(1, n_steps + 1),
            "split_origin": ["train_file"] * n_steps,
            "fault_id": [2] * n_steps,
            "is_unseen_fault_holdout": [False] * n_steps,
            "y_detect": [1] * n_steps,
            "y_diag": [2] * n_steps,
            cols[0]: np.full(n_steps, 1000.0),
            cols[1]: np.full(n_steps, 20.0),
            cols[2]: np.full(n_steps, 5.0),
            cols[3]: np.full(n_steps, 1.0),
        }
    )
    return pd.concat([r1, r2], ignore_index=True)


def test_m3_config_load() -> None:
    cfg = load_m3_config(Path("configs/m3_ml_models.yaml"))
    assert cfg["milestone"] == "M3"
    assert cfg["input"]["unseen_fault_holdout_ids"] == [1, 8, 13]
    assert cfg["detection"]["consecutive_samples"] == 3


def test_causal_features_zero_cross_run_or_future_leakage() -> None:
    cols = FEATURE_COLUMNS[:4]
    df = _toy_runs(n_steps=12)
    feat_df, feat_names = engineer_causal_features(df, base_cols=cols, rolling_window=5)
    assert len(feat_names) == 16  # 4 * 4

    run_b_first = feat_df[(feat_df["run_id"] == "run_b") & (feat_df["sample_idx"] == 1)].iloc[0]
    # Must NOT subtract run_a's final value (11) from run_b's sample 1 (1000)
    assert run_b_first[f"{cols[0]}_diff1"] == 0.0
    assert run_b_first[f"{cols[0]}_rmean5"] == 1000.0
    assert run_b_first[f"{cols[0]}_rstd5"] == 0.0

    # Future-invariance check: mutating run_a sample >= 6 must NOT alter features at sample 5
    df_mut = df.copy()
    df_mut.loc[(df_mut["run_id"] == "run_a") & (df_mut["sample_idx"] >= 6), cols[0]] = 99999.0
    feat_mut, _ = engineer_causal_features(df_mut, base_cols=cols, rolling_window=5)
    orig_s5 = feat_df[(feat_df["run_id"] == "run_a") & (feat_df["sample_idx"] == 5)][feat_names].to_numpy()
    mut_s5 = feat_mut[(feat_mut["run_id"] == "run_a") & (feat_mut["sample_idx"] == 5)][feat_names].to_numpy()
    np.testing.assert_allclose(orig_s5, mut_s5, rtol=1e-12, atol=1e-12)


def test_normal_and_supervised_leakage_guards() -> None:
    cfg = load_m3_config(Path("configs/m3_ml_models.yaml"))
    cols = FEATURE_COLUMNS[:4]
    df = _toy_runs(n_steps=10)

    # Passing faulty rows to normal-only detector must fail
    with pytest.raises(RuntimeError, match="faulty rows detected"):
        fit_normal_only_detectors(df, cols, cfg)

    # Passing unseen-fault holdouts to supervised detector/diagnosis must fail
    df_unseen = df.copy()
    df_unseen.loc[df_unseen["run_id"] == "run_b", "fault_id"] = 13
    with pytest.raises(RuntimeError, match="unseen faults"):
        fit_supervised_binary_detectors(df_unseen, cols, {1, 8, 13}, cfg)

    with pytest.raises(RuntimeError, match="fault_id=0 rows passed"):
        fit_diagnosis_classifiers(df, cols, {1, 8, 13}, cfg)


def test_evaluate_diagnosis_predictions_metrics() -> None:
    y_true = np.array([2, 2, 4, 4, 5, 5])
    y_pred = np.array([2, 4, 4, 4, 5, 5])
    res = evaluate_diagnosis_predictions(y_true, y_pred, classes=[2, 4, 5])
    assert res["accuracy"] == pytest.approx(5.0 / 6.0, abs=1e-4)
    assert res["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 1.0) / 3.0, abs=1e-4)
    assert res["confusion_matrix"].shape == (3, 3)
