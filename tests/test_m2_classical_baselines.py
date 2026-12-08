"""Unit & integration tests for Milestone 2 classical statistical monitoring baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.m2_classical_baselines import (
    apply_persistence_filter,
    compute_pca_statistics,
    compute_run_detection_delay,
    count_alarm_events,
    fit_normal_scaler_and_pca,
    load_m2_config,
    univariate_shewhart_flags,
)


def test_m2_config_load() -> None:
    from pathlib import Path

    cfg = load_m2_config(Path("configs/m2_classical_baselines.yaml"))
    assert cfg["milestone"] == "M2"
    assert cfg["pca_mspc"]["variance_threshold"] == 0.90
    assert cfg["pca_mspc"]["alpha"] == 0.01
    assert cfg["univariate_shewhart"]["z_threshold"] == 3.0


def test_fit_normal_scaler_and_pca_rejects_test_and_faulty_rows() -> None:
    rng = np.random.default_rng(123)
    cols = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{j}" for j in range(1, 12)]
    df = pd.DataFrame(rng.normal(size=(100, 52)), columns=cols)
    df["split_origin"] = "test_file"
    df["fault_id"] = 0

    with pytest.raises(RuntimeError, match="test_file rows"):
        fit_normal_scaler_and_pca(df, cols)

    df["split_origin"] = "train_file"
    df.loc[50, "fault_id"] = 4
    with pytest.raises(RuntimeError, match="faulty rows"):
        fit_normal_scaler_and_pca(df, cols)


def test_t2_and_q_residual_equations_exact() -> None:
    rng = np.random.default_rng(7)
    cols = [f"f{i}" for i in range(6)]
    # Construct correlated rank-2 normal data + tiny noise
    z1 = rng.normal(size=300)
    z2 = rng.normal(size=300)
    X = np.column_stack(
        [
            z1,
            2.0 * z1 + 0.01 * rng.normal(size=300),
            z2,
            -1.5 * z2 + 0.01 * rng.normal(size=300),
            0.5 * z1 + 0.5 * z2 + 0.01 * rng.normal(size=300),
            0.01 * rng.normal(size=300),
        ]
    )
    df = pd.DataFrame(X, columns=cols)
    df["split_origin"] = "train_file"
    df["fault_id"] = 0

    bundle = fit_normal_scaler_and_pca(df, cols, variance_threshold=0.90, alpha=0.01)
    assert bundle["n_components"] <= 3

    Z, t2, q_spe = compute_pca_statistics(X, bundle)
    P = bundle["loadings_k"]
    eig = bundle["eigvals_k"]
    expected_t2 = np.sum(((Z @ P) ** 2) / eig, axis=1)
    expected_q = np.sum((Z - (Z @ P) @ P.T) ** 2, axis=1)

    np.testing.assert_allclose(t2, expected_t2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(q_spe, expected_q, rtol=1e-10, atol=1e-10)

    # Inject a pure residual-subspace spike in feature 5 (orthogonal to dominant PCs) -> Q jumps
    X_anom = X[:5].copy()
    X_anom[0, 5] += 10.0
    _, _, q_anom = compute_pca_statistics(X_anom, bundle)
    assert q_anom[0] > bundle["q_limit"]


def test_detection_delay_sample_161_and_event_counting() -> None:
    flags = np.array([False, True, True, True, False, True, True, False], dtype=bool)
    confirmed = apply_persistence_filter(flags, consecutive_samples=3)
    assert confirmed.tolist() == [False, False, False, True, False, False, False, False]
    assert count_alarm_events(flags) == 2
    assert count_alarm_events(confirmed) == 1

    # Construct a synthetic test run spanning samples 155..170 with onset at 161
    samples = np.arange(155, 171)
    alarm = np.zeros(len(samples), dtype=bool)
    alarm[samples == 157] = True       # 1 pre-fault false alarm
    alarm[samples >= 164] = True       # First alarm 3 steps after onset (164 - 161 = 3)
    df_run = pd.DataFrame({"sample_idx": samples, "alarm_col": alarm})

    delay = compute_run_detection_delay(df_run, "alarm_col", onset_sample_1based=161, sampling_minutes=3.0)
    assert delay["detected"] is True
    assert delay["first_alarm_sample"] == 164
    assert delay["delay_samples"] == 3
    assert delay["delay_minutes"] == 9.0
    assert delay["pre_onset_events"] == 1
    assert delay["pre_onset_far"] == pytest.approx(1.0 / 6.0)
    assert delay["recall"] == pytest.approx(7.0 / 10.0)
    assert delay["mdr"] == pytest.approx(3.0 / 10.0)


def test_univariate_shewhart_persistence_rule() -> None:
    Z = np.zeros((6, 52), dtype=float)
    # 1 variable exceeds at t=0,1,2 -> should NOT trigger min_vars=2
    Z[0:3, 0] = 4.0
    # 2 variables exceed at t=3,4,5 -> SHOULD trigger confirmed at t=5
    Z[3:6, 0:2] = 3.5
    n_viol, raw, conf = univariate_shewhart_flags(Z, z_threshold=3.0, min_violating_vars=2, consecutive_samples=3)
    assert n_viol.tolist() == [1, 1, 1, 2, 2, 2]
    assert raw.tolist() == [False, False, False, True, True, True]
    assert conf.tolist() == [False, False, False, False, False, True]
