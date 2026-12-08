"""Unit & integration tests for Milestone 1 experimental protocol & leakage prevention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.m1_build_protocol import (
    FEATURE_COLUMNS,
    build_causal_window_index,
    fit_train_standardizer,
    load_protocol_config,
)


def test_m1_config_unseen_holdout_and_window_params() -> None:
    cfg = load_protocol_config(Path("configs/m1_experimental_protocol.yaml"))
    assert cfg["milestone"] == "M1"
    assert cfg["protocol"]["unseen_fault_holdout_ids"] == [1, 8, 13]
    assert cfg["input"]["test_fault_onset_sample_1based"] == 161
    assert cfg["protocol"]["causal_window"]["causality"] == "trailing_only"


def test_processed_parquet_and_audit_artifacts_exist_and_align() -> None:
    traj = pd.read_parquet("data/processed/tep_trajectories.parquet")
    manifest = pd.read_parquet("data/processed/m1_split_manifest.parquet")
    audit = json.loads(Path("data/interim/m1_protocol_audit.json").read_text(encoding="utf-8"))

    assert traj.shape == (31700, 14 + len(FEATURE_COLUMNS))
    assert manifest.shape[0] == 44
    assert audit["all_checks_passed"] is True
    assert traj[FEATURE_COLUMNS].isna().sum().sum() == 0


def test_fault_onset_sample_161_and_detect_vs_diag_separation() -> None:
    traj = pd.read_parquet("data/processed/tep_trajectories.parquet")

    # Normal runs always have y_detect == 0 and y_diag == 0
    norm_runs = traj[traj["fault_id"] == 0]
    assert (norm_runs["y_detect"] == 0).all()
    assert (norm_runs["y_diag"] == 0).all()

    # Train fault runs are active across all 480 samples
    train_faulty = traj[(traj["split_origin"] == "train_file") & (traj["fault_id"] > 0)]
    assert (train_faulty["is_fault_active"] == 1).all()
    assert (train_faulty["y_detect"] == 1).all()
    assert (train_faulty["y_diag"] == train_faulty["fault_id"]).all()

    # Test fault runs have pre-onset normal baseline (1..160) and onset at sample 161 (161..960)
    test_faulty = traj[(traj["split_origin"] == "test_file") & (traj["fault_id"] > 0)]
    pre = test_faulty[test_faulty["sample_idx"] < 161]
    post = test_faulty[test_faulty["sample_idx"] >= 161]
    assert (pre["is_fault_active"] == 0).all()
    assert (pre["y_detect"] == 0).all()
    assert (pre["y_diag"] == 0).all()
    assert (post["is_fault_active"] == 1).all()
    assert (post["y_detect"] == 1).all()
    assert (post["y_diag"] == post["fault_id"]).all()


def test_zero_run_overlap_and_unseen_fault_holdout_isolation() -> None:
    manifest = pd.read_parquet("data/processed/m1_split_manifest.parquet")

    train_roles = {"normal_train", "supervised_train", "unseen_fault_excluded_train"}
    test_roles = {"untouched_test_normal", "untouched_test_seen_fault", "untouched_test_unseen_fault"}

    train_runs = set(manifest.loc[manifest["evaluation_role"].isin(train_roles), "run_id"])
    test_runs = set(manifest.loc[manifest["evaluation_role"].isin(test_roles), "run_id"])
    assert train_runs.isdisjoint(test_runs)

    sup_faults = set(manifest.loc[manifest["evaluation_role"] == "supervised_train", "fault_id"])
    assert sup_faults.isdisjoint({1, 8, 13})
    assert len(sup_faults) == 18

    unseen_test_faults = set(
        manifest.loc[manifest["evaluation_role"] == "untouched_test_unseen_fault", "fault_id"]
    )
    assert unseen_test_faults == {1, 8, 13}


def test_causal_trailing_window_index_no_future_or_cross_run_leakage() -> None:
    traj = pd.read_parquet("data/processed/tep_trajectories.parquet")
    win_df = build_causal_window_index(traj, window_length=20, stride=1)

    # Exact count: (500-19) + 21*(480-19) + 22*(960-19) = 30,864
    assert len(win_df) == 30864
    assert (win_df["end_sample"] == win_df["target_sample"]).all()
    assert (win_df["end_sample"] - win_df["start_sample"] == 19).all()

    # Check transition boundary at sample 160 -> 161 in test_f04: window at 160 must label 0, 161 must label 1
    f4_wins = win_df[win_df["run_id"] == "test_f04"].set_index("target_sample")
    assert f4_wins.loc[160, "y_detect"] == 0
    assert f4_wins.loc[160, "y_diag"] == 0
    assert f4_wins.loc[161, "y_detect"] == 1
    assert f4_wins.loc[161, "y_diag"] == 4


def test_scaler_fit_isolation_rejects_test_and_unseen_rows() -> None:
    traj = pd.read_parquet("data/processed/tep_trajectories.parquet")
    scaler = fit_train_standardizer(traj, FEATURE_COLUMNS, allowed_roles=("normal_train",))
    assert int(scaler["n_fit_rows"][0]) == 500

    normal_train_vals = traj.loc[traj["evaluation_role"] == "normal_train", FEATURE_COLUMNS].to_numpy()
    np.testing.assert_allclose(scaler["mean"], normal_train_vals.mean(axis=0), rtol=1e-12, atol=1e-12)

    # Attempting to fit on test-only rows must fail
    test_only = traj[traj["split_origin"] == "test_file"]
    with pytest.raises(ValueError, match="no rows match allowed_roles"):
        fit_train_standardizer(test_only, FEATURE_COLUMNS, allowed_roles=("normal_train",))

    # Passing test rows even with allowed_roles overridden must trigger the split_origin leakage guard
    with pytest.raises(RuntimeError, match="test_file rows inside standardizer fit"):
        fit_train_standardizer(test_only, FEATURE_COLUMNS, allowed_roles=("untouched_test_normal",))
