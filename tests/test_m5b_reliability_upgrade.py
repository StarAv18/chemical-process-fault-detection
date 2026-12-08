"""Unit tests for Milestone 5b calibrated multi-paradigm stacking & diagnosis upgrade."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from src.m1_build_protocol import FEATURE_COLUMNS
from src.m4b_reliability_upgrade import causal_smooth_probabilities
from src.m5b_reliability_upgrade import (
    apply_temperature_scaling,
    build_cluster_class_weights,
    compute_selective_prediction_curve,
    fit_calibrated_diagnosis_ensemble,
    fit_multi_paradigm_detector,
    fit_temperature_scaler,
    load_m5b_config,
)


def test_m5b_config_schema() -> None:
    cfg = load_m5b_config(Path("configs/m5b_reliability_upgrade.yaml"))
    assert cfg["milestone"] == "M5b"
    assert cfg["detection_stack"]["consecutive_samples"] == 3
    assert abs(sum(cfg["detection_stack"]["paradigm_weights"].values()) - 1.0) < 1e-9
    assert cfg["diagnosis_ensemble"]["causal_prob_smooth_window"] == 8
    assert cfg["diagnosis_ensemble"]["confused_cluster_weights"]["cluster_3_9_15"] == 2.0


def test_cluster_class_weights_and_temperature_scaling() -> None:
    seen = [2, 3, 4, 9, 10, 15, 16, 20]
    w_map = build_cluster_class_weights(seen, {"cluster_3_9_15": 2.0, "cluster_10_16": 1.5})
    assert w_map[3] == 2.0 and w_map[9] == 2.0 and w_map[15] == 2.0
    assert w_map[10] == 1.5 and w_map[16] == 1.5
    assert w_map[2] == 1.0 and w_map[4] == 1.0 and w_map[20] == 1.0

    # Underconfident probabilities (pulled toward uniform) -> temperature scaler learns T < 1.0
    rng = np.random.default_rng(7)
    y_enc = rng.integers(0, 3, size=120)
    raw = np.full((120, 3), 0.25)
    raw[np.arange(120), y_enc] = 0.50
    t_opt = fit_temperature_scaler(raw, y_enc)
    assert t_opt < 1.0
    cal = apply_temperature_scaling(raw, t_opt)
    assert cal.shape == raw.shape
    np.testing.assert_allclose(cal.sum(axis=1), np.ones(120), atol=1e-7)


def test_selective_prediction_monotonicity_and_auroc() -> None:
    le = LabelEncoder()
    le.fit([2, 4, 5])
    probs_seen = np.array(
        [
            [0.92, 0.04, 0.04],
            [0.82, 0.10, 0.08],
            [0.65, 0.20, 0.15],
            [0.45, 0.35, 0.20],
        ]
    )
    y_seen = np.array([2, 2, 2, 4])
    probs_unseen = np.array(
        [
            [0.40, 0.30, 0.30],
            [0.50, 0.25, 0.25],
            [0.35, 0.35, 0.30],
        ]
    )
    out = compute_selective_prediction_curve(
        y_seen_true=y_seen,
        probs_seen=probs_seen,
        probs_unseen=probs_unseen,
        seen_classes=[2, 4, 5],
        label_encoder=le,
        thresholds=[0.30, 0.50, 0.70, 0.90],
    )
    assert out["open_set_auroc_max_prob"] > 0.8
    covs = [p["seen_coverage_pct"] for p in out["curve"]]
    rejs = [p["unseen_rejection_rate_pct"] for p in out["curve"]]
    assert covs == sorted(covs, reverse=True)
    assert rejs == sorted(rejs)


def test_m5b_leakage_guards_reject_test_and_unseen_holdouts() -> None:
    cfg = load_m5b_config(Path("configs/m5b_reliability_upgrade.yaml"))
    n = 10
    df = pd.DataFrame(
        {
            "run_id": ["test_f00"] * n,
            "split_origin": ["test_file"] * n,
            "evaluation_role": ["untouched_test_normal"] * n,
            "sub_segment_role": ["normal_train_fit"] * n,
            "fault_id": [0] * n,
            "y_detect": [0] * n,
            "y_diag": [0] * n,
            "sample_idx": np.arange(1, n + 1),
            **{c: np.zeros(n) for c in FEATURE_COLUMNS},
        }
    )
    with pytest.raises(RuntimeError, match="Leakage"):
        fit_multi_paradigm_detector(df, df, FEATURE_COLUMNS, {1, 8, 13}, cfg)

    df_unseen = df.copy()
    df_unseen["split_origin"] = "train_file"
    df_unseen["evaluation_role"] = "supervised_train"
    df_unseen["fault_id"] = 1
    df_unseen["y_diag"] = 1
    df_unseen["y_detect"] = 1
    with pytest.raises(RuntimeError, match="Leakage"):
        fit_calibrated_diagnosis_ensemble(df_unseen, FEATURE_COLUMNS, {1, 8, 13}, cfg)


def test_causal_w8_smoothing_cross_run_isolation() -> None:
    meta = pd.DataFrame({"run_id": ["r1"] * 4 + ["r2"] * 3, "sample_idx": [1, 2, 3, 4, 1, 2, 3]})
    probs = np.vstack(
        [
            np.tile([1.0, 0.0], (4, 1)),
            np.tile([0.0, 1.0], (3, 1)),
        ]
    )
    sm = causal_smooth_probabilities(meta, probs, window=8)
    np.testing.assert_allclose(sm[3], [1.0, 0.0])
    np.testing.assert_allclose(sm[4], [0.0, 1.0])
