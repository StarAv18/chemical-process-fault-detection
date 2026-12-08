"""Unit & integration tests for Milestone 4 Temporal Autoencoder & variable localization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.m1_build_protocol import FEATURE_COLUMNS
from src.m4_temporal_and_localization import (
    build_causal_flattened_windows,
    compute_window_var_reconstruction_errors,
    fit_temporal_autoencoder,
    load_m4_config,
)


def _toy_window_df(n_steps: int = 25) -> pd.DataFrame:
    cols = FEATURE_COLUMNS[:4]
    rows = []
    for rid, base in [("run_a", 0.0), ("run_b", 500.0)]:
        d = {
            "run_id": [rid] * n_steps,
            "split_origin": ["train_file"] * n_steps,
            "evaluation_role": ["normal_train"] * n_steps,
            "fault_id": [0] * n_steps,
            "is_fault_active": [0] * n_steps,
            "is_unseen_fault_holdout": [False] * n_steps,
            "sample_idx": np.arange(1, n_steps + 1),
        }
        for k, c in enumerate(cols):
            d[c] = base + np.arange(n_steps, dtype=float) + k
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def test_m4_config_load() -> None:
    cfg = load_m4_config(Path("configs/m4_temporal_and_localization.yaml"))
    assert cfg["milestone"] == "M4"
    assert cfg["temporal_autoencoder"]["window_length"] == 20
    assert cfg["localization"]["representative_fault_ids"] == [1, 4, 8, 13, 15]


def test_causal_flattened_windows_zero_cross_run_or_future_leakage() -> None:
    cols = FEATURE_COLUMNS[:4]
    df = _toy_window_df(n_steps=25)
    X_win, meta = build_causal_flattened_windows(df, feature_cols=cols, window_length=5, stride=1)

    # 2 runs * (25 - 4) = 42 windows; zero cross-run bridging
    assert len(X_win) == 42
    assert (meta["sample_idx"] - meta["start_sample"] == 4).all()

    # First window of run_b must contain ONLY values >= 500.0 (never leaking run_a's <= 25 values)
    b_first_idx = meta[(meta["run_id"] == "run_b") & (meta["sample_idx"] == 5)].index[0]
    assert np.all(X_win[b_first_idx] >= 500.0)

    # Future-invariance check: mutating sample_idx >= 11 in run_a must NOT alter window ending at 10
    df_mut = df.copy()
    df_mut.loc[(df_mut["run_id"] == "run_a") & (df_mut["sample_idx"] >= 11), cols[0]] = -99999.0
    X_mut, meta_mut = build_causal_flattened_windows(df_mut, feature_cols=cols, window_length=5, stride=1)
    idx_10 = meta[(meta["run_id"] == "run_a") & (meta["sample_idx"] == 10)].index[0]
    idx_10_m = meta_mut[(meta_mut["run_id"] == "run_a") & (meta_mut["sample_idx"] == 10)].index[0]
    np.testing.assert_allclose(X_win[idx_10], X_mut[idx_10_m], rtol=1e-12, atol=1e-12)


def test_per_variable_reconstruction_error_sum_equality() -> None:
    rng = np.random.default_rng(11)
    W, P, N = 20, 52, 15
    X_true = rng.normal(size=(N, W * P))
    X_pred = rng.normal(size=(N, W * P))
    per_var, total_q = compute_window_var_reconstruction_errors(X_true, X_pred, W, P)
    assert per_var.shape == (N, P)
    np.testing.assert_allclose(per_var.sum(axis=1), total_q, rtol=1e-12, atol=1e-12)
    expected_total = np.mean(((X_true - X_pred) ** 2).reshape(N, W, P), axis=1).sum(axis=1)
    np.testing.assert_allclose(total_q, expected_total, rtol=1e-12, atol=1e-12)


def test_fit_temporal_autoencoder_rejects_test_and_faulty_rows() -> None:
    cfg = load_m4_config(Path("configs/m4_temporal_and_localization.yaml"))
    df = _toy_window_df(n_steps=25)
    df["sub_segment_role"] = np.where(df["sample_idx"] <= 15, "normal_train_fit", "normal_val_internal")

    df_test = df.copy()
    df_test["split_origin"] = "test_file"
    with pytest.raises(RuntimeError, match="test_file rows"):
        fit_temporal_autoencoder(df_test, FEATURE_COLUMNS[:4], cfg)

    df_fault = df.copy()
    df_fault.loc[0, "fault_id"] = 4
    with pytest.raises(RuntimeError, match="faulty rows"):
        fit_temporal_autoencoder(df_fault, FEATURE_COLUMNS[:4], cfg)


def test_shap_tree_explainer_attribution_shape() -> None:
    import shap
    from xgboost import XGBClassifier

    rng = np.random.default_rng(5)
    X = rng.normal(size=(60, 8))
    y = np.repeat([0, 1, 2], 20)
    clf = XGBClassifier(n_estimators=10, max_depth=3, tree_method="hist", random_state=42)
    clf.fit(X, y)

    explainer = shap.TreeExplainer(clf)
    vals = explainer.shap_values(X[:5])
    arr = np.stack(vals, axis=-1) if isinstance(vals, list) else np.asarray(vals)
    assert arr.shape == (5, 8, 3)

