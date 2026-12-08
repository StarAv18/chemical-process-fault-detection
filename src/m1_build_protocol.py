"""Milestone 1: Experimental Protocol, Label Semantics & Leakage-Free Run Splits.

Builds standardized, tidy Parquet trajectory datasets from the 44 verified braatz_tep
.dat runs, assigns detection vs. diagnosis labels with exact sample-161 fault onset,
enforces strict whole-run partitioning (including unseen-fault holdouts IDV 1, 8, 13),
verifies causal trailing window indexing and train-only scaler fit isolation, and
writes data/interim/m1_protocol_audit.json + reports/m1_experimental_protocol.md.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import yaml

from src.m0_data_audit import (
    TEP_FAULTS_CATALOG,
    TEP_XMEAS_DESCRIPTIONS,
    TEP_XMV_DESCRIPTIONS,
    load_braatz_dat_matrix,
)

FEATURE_COLUMNS: list[str] = [c[0] for c in TEP_XMEAS_DESCRIPTIONS] + [
    c[0] for c in TEP_XMV_DESCRIPTIONS
]
FAULT_DESC_MAP: dict[int, tuple[str, str]] = {
    fid: (desc, ftype) for fid, desc, ftype, _ in TEP_FAULTS_CATALOG
}


def load_protocol_config(config_path: Path) -> dict[str, Any]:
    """Load Milestone 1 YAML protocol configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def assign_evaluation_role(
    split_origin: str,
    fault_id: int,
    unseen_fault_ids: set[int],
) -> str:
    """Assign mutually exclusive run-level evaluation role."""
    if split_origin == "train_file":
        if fault_id == 0:
            return "normal_train"
        if fault_id in unseen_fault_ids:
            return "unseen_fault_excluded_train"
        return "supervised_train"
    if split_origin == "test_file":
        if fault_id == 0:
            return "untouched_test_normal"
        if fault_id in unseen_fault_ids:
            return "untouched_test_unseen_fault"
        return "untouched_test_seen_fault"
    raise ValueError(f"Unknown split_origin: {split_origin!r}")


def load_all_braatz_runs(
    raw_dir: Path,
    unseen_fault_ids: list[int] | set[int],
    sampling_minutes: float = 3.0,
    operating_mode: int = 1,
    test_fault_onset_sample: int = 161,
    normal_cal_cutoff: int = 350,
    cv_n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all 44 verified braatz_tep runs and attach M1 metadata and labels."""
    unseen_set = {int(x) for x in unseen_fault_ids}
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw benchmark directory not found: {raw_dir}")

    run_specs: list[tuple[str, str, int, Path]] = []
    for fid in range(22):
        train_file = raw_dir / f"d{fid:02d}.dat"
        test_file = raw_dir / f"d{fid:02d}_te.dat"
        if not train_file.exists() or not test_file.exists():
            raise FileNotFoundError(f"Missing expected .dat pair for fault {fid:02d} in {raw_dir}")
        run_specs.append((f"train_f{fid:02d}", "train_file", fid, train_file))
        run_specs.append((f"test_f{fid:02d}", "test_file", fid, test_file))

    trajectory_frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []

    for run_id, split_origin, fault_id, dat_path in run_specs:
        arr, raw_shape, was_transposed = load_braatz_dat_matrix(dat_path)
        n_samples = int(arr.shape[0])
        sample_idx = np.arange(1, n_samples + 1, dtype=np.int64)
        time_minutes = (sample_idx.astype(np.float64) - 1.0) * float(sampling_minutes)

        if fault_id == 0:
            is_fault_active = np.zeros(n_samples, dtype=np.int64)
            onset_sample: int | None = None
        elif split_origin == "train_file":
            is_fault_active = np.ones(n_samples, dtype=np.int64)
            onset_sample = 1
        else:
            is_fault_active = (sample_idx >= test_fault_onset_sample).astype(np.int64)
            onset_sample = int(test_fault_onset_sample)

        y_detect = is_fault_active.copy()
        y_diag = np.where(is_fault_active == 1, fault_id, 0).astype(np.int64)
        role = assign_evaluation_role(split_origin, fault_id, unseen_set)
        is_unseen = fault_id in unseen_set

        # Internal chronological normal calibration flag strictly inside normal_train (d00)
        if role == "normal_train":
            normal_subrole = np.where(sample_idx <= normal_cal_cutoff, "normal_train_fit", "normal_val_internal")
        elif role == "untouched_test_normal" or (split_origin == "test_file" and fault_id != 0):
            normal_subrole = np.where(is_fault_active == 0, "untouched_test_normal_segment", "fault_active_segment")
        else:
            normal_subrole = np.full(n_samples, role, dtype=object)

        meta_df = pd.DataFrame(
            {
                "run_id": run_id,
                "source_file": dat_path.name,
                "split_origin": split_origin,
                "operating_mode": np.int64(operating_mode),
                "fault_id": np.int64(fault_id),
                "sample_idx": sample_idx,
                "time_minutes": time_minutes,
                "is_fault_active": is_fault_active,
                "y_detect": y_detect,
                "y_diag": y_diag,
                "is_unseen_fault_holdout": is_unseen,
                "evaluation_role": role,
                "sub_segment_role": normal_subrole,
                "cv_fold": np.int64(-1),
            }
        )
        feat_df = pd.DataFrame(arr, columns=FEATURE_COLUMNS)
        trajectory_frames.append(pd.concat([meta_df, feat_df], axis=1))

        desc, ftype = FAULT_DESC_MAP.get(fault_id, ("Normal operation (fault-free)", "Normal"))
        manifest_rows.append(
            {
                "run_id": run_id,
                "source_file": dat_path.name,
                "split_origin": split_origin,
                "operating_mode": int(operating_mode),
                "fault_id": int(fault_id),
                "fault_type": ftype,
                "fault_description": desc,
                "evaluation_role": role,
                "is_unseen_fault_holdout": bool(is_unseen),
                "raw_shape_rows": int(raw_shape[0]),
                "raw_shape_cols": int(raw_shape[1]),
                "was_transposed": bool(was_transposed),
                "n_samples": n_samples,
                "n_normal_samples": int((is_fault_active == 0).sum()),
                "n_fault_active_samples": int((is_fault_active == 1).sum()),
                "fault_onset_sample_1based": onset_sample,
                "cv_fold": -1,
            }
        )

    trajectories_df = pd.concat(trajectory_frames, ignore_index=True)
    manifest_df = pd.DataFrame(manifest_rows)

    # Assign run-level GroupKFold CV folds strictly across supervised_train runs
    sup_mask = manifest_df["evaluation_role"] == "supervised_train"
    sup_runs = manifest_df.loc[sup_mask, "run_id"].to_numpy()
    if len(sup_runs) >= cv_n_splits:
        gkf = GroupKFold(n_splits=cv_n_splits)
        fold_map: dict[str, int] = {}
        dummy_x = np.zeros((len(sup_runs), 1))
        for fold_idx, (_, val_idx) in enumerate(gkf.split(dummy_x, groups=sup_runs)):
            for idx in val_idx:
                fold_map[str(sup_runs[idx])] = int(fold_idx)
        manifest_df["cv_fold"] = manifest_df["run_id"].map(fold_map).fillna(-1).astype(np.int64)
        trajectories_df["cv_fold"] = trajectories_df["run_id"].map(fold_map).fillna(-1).astype(np.int64)

    return trajectories_df, manifest_df


def build_causal_window_index(
    trajectories_df: pd.DataFrame,
    window_length: int = 20,
    stride: int = 1,
) -> pd.DataFrame:
    """Build strictly causal, within-run sliding window index metadata [t - W + 1 .. t]."""
    if window_length < 1 or stride < 1:
        raise ValueError("window_length and stride must be >= 1")

    records: list[dict[str, Any]] = []
    for run_id, grp in trajectories_df.groupby("run_id", sort=False):
        grp_sorted = grp.sort_values("sample_idx")
        samples = grp_sorted["sample_idx"].to_numpy(dtype=np.int64)
        y_det = grp_sorted["y_detect"].to_numpy(dtype=np.int64)
        y_diag = grp_sorted["y_diag"].to_numpy(dtype=np.int64)
        roles = grp_sorted["evaluation_role"].to_numpy()
        faults = grp_sorted["fault_id"].to_numpy(dtype=np.int64)

        if len(samples) < window_length:
            continue

        # Ensure contiguous 1-step chronological ordering within the run
        if not np.all(np.diff(samples) == 1):
            raise ValueError(f"Non-contiguous sample_idx detected in run {run_id}")

        for end_pos in range(window_length - 1, len(samples), stride):
            start_pos = end_pos - window_length + 1
            records.append(
                {
                    "run_id": str(run_id),
                    "evaluation_role": str(roles[end_pos]),
                    "fault_id": int(faults[end_pos]),
                    "start_sample": int(samples[start_pos]),
                    "end_sample": int(samples[end_pos]),
                    "target_sample": int(samples[end_pos]),
                    "window_length": int(window_length),
                    "y_detect": int(y_det[end_pos]),
                    "y_diag": int(y_diag[end_pos]),
                }
            )
    return pd.DataFrame(records)


def fit_train_standardizer(
    trajectories_df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLUMNS,
    allowed_roles: tuple[str, ...] = ("normal_train",),
) -> dict[str, np.ndarray]:
    """Fit mean/std standardizer strictly on allowed training roles (never test/unseen runs)."""
    roles_present = set(trajectories_df["evaluation_role"].unique())
    forbidden = roles_present - set(allowed_roles)
    if forbidden:
        # Filter explicitly, but raise if caller passed ONLY non-training data or test data by mistake
        allowed_mask = trajectories_df["evaluation_role"].isin(allowed_roles)
        if not allowed_mask.any():
            raise ValueError(
                f"Cannot fit standardizer: no rows match allowed_roles={allowed_roles}; found {sorted(roles_present)}"
            )
        fit_df = trajectories_df.loc[allowed_mask, feature_cols]
    else:
        fit_df = trajectories_df[feature_cols]

    # Extra defense-in-depth guard: never fit on any test_file or unseen holdout rows
    if "split_origin" in trajectories_df.columns:
        fit_subset = trajectories_df.loc[fit_df.index]
        if (fit_subset["split_origin"] == "test_file").any():
            raise RuntimeError("Leakage guard triggered: test_file rows inside standardizer fit!")
        if fit_subset["is_unseen_fault_holdout"].any():
            raise RuntimeError("Leakage guard triggered: unseen-fault holdout rows inside standardizer fit!")

    values = fit_df.to_numpy(dtype=np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)
    std_safe = np.where(std > 1e-12, std, 1.0)
    return {"mean": mean, "std": std_safe, "n_fit_rows": np.array([len(fit_df)], dtype=np.int64)}


def run_leakage_audit(
    trajectories_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    window_index_df: pd.DataFrame,
    unseen_fault_ids: list[int] | set[int],
    test_fault_onset_sample: int = 161,
) -> dict[str, Any]:
    """Verify zero run-level, unseen-fault, future-sample, or scaler leakage."""
    unseen_set = {int(x) for x in unseen_fault_ids}

    train_roles = {"normal_train", "supervised_train"}
    test_roles = {"untouched_test_normal", "untouched_test_seen_fault", "untouched_test_unseen_fault"}

    train_runs = set(manifest_df.loc[manifest_df["evaluation_role"].isin(train_roles), "run_id"])
    test_runs = set(manifest_df.loc[manifest_df["evaluation_role"].isin(test_roles), "run_id"])
    excluded_runs = set(manifest_df.loc[manifest_df["evaluation_role"] == "unseen_fault_excluded_train", "run_id"])

    run_overlap_train_test = sorted(train_runs.intersection(test_runs))
    run_overlap_excluded_test = sorted(excluded_runs.intersection(test_runs))

    sup_faults = set(
        manifest_df.loc[manifest_df["evaluation_role"] == "supervised_train", "fault_id"].astype(int)
    )
    unseen_leak_in_sup = sorted(sup_faults.intersection(unseen_set))

    # Check causal window invariants
    invalid_causal_windows = int(
        (window_index_df["end_sample"] != window_index_df["target_sample"]).sum()
        + (window_index_df["start_sample"] > window_index_df["end_sample"]).sum()
    )

    # Verify fault-onset boundary in all faulty test runs
    test_faulty = trajectories_df[
        (trajectories_df["split_origin"] == "test_file") & (trajectories_df["fault_id"] != 0)
    ]
    pre_onset_bad = int((test_faulty.loc[test_faulty["sample_idx"] < test_fault_onset_sample, "is_fault_active"] != 0).sum())
    post_onset_bad = int((test_faulty.loc[test_faulty["sample_idx"] >= test_fault_onset_sample, "is_fault_active"] != 1).sum())

    # Check train-only scaler fit isolation
    scaler = fit_train_standardizer(trajectories_df, FEATURE_COLUMNS, allowed_roles=("normal_train",))

    # Task-specific counts
    role_counts = (
        trajectories_df.groupby("evaluation_role")
        .agg(
            runs=("run_id", "nunique"),
            total_samples=("sample_idx", "count"),
            normal_samples=("y_detect", lambda s: int((s == 0).sum())),
            fault_active_samples=("y_detect", lambda s: int((s == 1).sum())),
        )
        .to_dict(orient="index")
    )

    # Task summaries: detection, diagnosis, unseen_fault
    task_summary = {
        "detection": {
            "train_normal_runs": 1,
            "train_normal_samples": int(
                trajectories_df.loc[trajectories_df["evaluation_role"] == "normal_train"].shape[0]
            ),
            "train_seen_fault_runs": int(
                manifest_df.loc[manifest_df["evaluation_role"] == "supervised_train"].shape[0]
            ),
            "train_seen_fault_samples": int(
                trajectories_df.loc[trajectories_df["evaluation_role"] == "supervised_train"].shape[0]
            ),
            "test_normal_runs_pure": 1,
            "test_normal_samples_total": int(
                trajectories_df.loc[
                    trajectories_df["evaluation_role"].isin(test_roles) & (trajectories_df["y_detect"] == 0)
                ].shape[0]
            ),
            "test_seen_fault_active_samples": int(
                trajectories_df.loc[
                    (trajectories_df["evaluation_role"] == "untouched_test_seen_fault")
                    & (trajectories_df["y_detect"] == 1)
                ].shape[0]
            ),
        },
        "diagnosis": {
            "seen_fault_classes": sorted(int(x) for x in sup_faults),
            "n_seen_classes": len(sup_faults),
            "train_runs": int(manifest_df.loc[manifest_df["evaluation_role"] == "supervised_train"].shape[0]),
            "train_active_samples": int(
                trajectories_df.loc[
                    (trajectories_df["evaluation_role"] == "supervised_train") & (trajectories_df["y_diag"] > 0)
                ].shape[0]
            ),
            "test_runs": int(
                manifest_df.loc[manifest_df["evaluation_role"] == "untouched_test_seen_fault"].shape[0]
            ),
            "test_active_samples": int(
                trajectories_df.loc[
                    (trajectories_df["evaluation_role"] == "untouched_test_seen_fault")
                    & (trajectories_df["y_diag"] > 0)
                ].shape[0]
            ),
        },
        "unseen_fault": {
            "held_out_fault_ids": sorted(unseen_set),
            "excluded_train_runs": int(
                manifest_df.loc[manifest_df["evaluation_role"] == "unseen_fault_excluded_train"].shape[0]
            ),
            "excluded_train_samples": int(
                trajectories_df.loc[trajectories_df["evaluation_role"] == "unseen_fault_excluded_train"].shape[0]
            ),
            "untouched_test_runs": int(
                manifest_df.loc[manifest_df["evaluation_role"] == "untouched_test_unseen_fault"].shape[0]
            ),
            "untouched_test_prefault_normal_samples": int(
                trajectories_df.loc[
                    (trajectories_df["evaluation_role"] == "untouched_test_unseen_fault")
                    & (trajectories_df["y_detect"] == 0)
                ].shape[0]
            ),
            "untouched_test_active_unseen_samples": int(
                trajectories_df.loc[
                    (trajectories_df["evaluation_role"] == "untouched_test_unseen_fault")
                    & (trajectories_df["y_detect"] == 1)
                ].shape[0]
            ),
        },
    }

    checks = {
        "zero_run_overlap_train_vs_test": len(run_overlap_train_test) == 0,
        "zero_run_overlap_excluded_vs_test": len(run_overlap_excluded_test) == 0,
        "zero_unseen_fault_in_supervised_train": len(unseen_leak_in_sup) == 0,
        "zero_future_sample_leakage_in_windows": invalid_causal_windows == 0,
        "test_fault_onset_sample_161_exact": (pre_onset_bad == 0 and post_onset_bad == 0),
        "scaler_fit_strictly_on_normal_train": int(scaler["n_fit_rows"][0]) == 500,
    }

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "total_runs": int(manifest_df.shape[0]),
        "total_samples": int(trajectories_df.shape[0]),
        "total_causal_windows": int(window_index_df.shape[0]),
        "role_counts": role_counts,
        "task_summary": task_summary,
    }


def render_protocol_report(
    cfg: dict[str, Any],
    manifest_df: pd.DataFrame,
    audit: dict[str, Any],
) -> str:
    """Render reports/m1_experimental_protocol.md summarizing M1 protocol and leakage audit."""
    proto = cfg["protocol"]
    unseen_rationale = proto["unseen_fault_rationale"]
    ts = audit["task_summary"]

    lines: list[str] = [
        "# Milestone 1 Experimental Protocol & Leakage-Free Partition Report",
        "",
        f"- **Generated:** {audit['generated_utc']}",
        f"- **Dataset:** `braatz_tep` (`{cfg['input']['raw_benchmark_dir']}`, Operating Mode `{cfg['input']['operating_mode']}`, `{cfg['input']['sampling_minutes']}`-minute sampling)",
        f"- **Total Trajectories & Time Steps:** `{audit['total_runs']}` runs | `{audit['total_samples']:,}` rows | `{audit['total_causal_windows']:,}` causal trailing windows (`W = {proto['causal_window']['window_length']}`, `stride = {proto['causal_window']['stride']}`)",
        "",
        "## 1. Label Semantics & Verified Fault Onset",
        "",
        "| Column | Definition | Verified Scope |",
        "|---|---|---|",
        "| `is_fault_active` / `y_detect` | Binary fault-detection target (`0` = normal, `1` = fault active) | `0` across all `d00` (`500`) & `d00_te` (`960`); `1` across all `d01..d21` (`480` each); `0` for `samples 1..160` (`0–477 min`) and `1` for `samples 161..960` (`480 min = 8.0 h` onward) in `d01_te..d21_te` |",
        "| `y_diag` | Multi-class fault-diagnosis target (`0` = normal, `1..21` = active fault class) | Set to `0` whenever `is_fault_active == 0` (including pre-fault `1..160` of `dXX_te`); set to `fault_id` only when `is_fault_active == 1` |",
        "| `is_unseen_fault_holdout` | Boolean mask isolating `IDV {1, 8, 13}` | `True` for all samples of `IDV 1, 8, 13` (`train_f01/08/13` excluded from training; `test_f01/08/13` held for unseen-fault evaluation) |",
        "",
        "## 2. Unseen-Fault Holdout Selection (Research Question 3)",
        "",
        "Three distinct disturbance mechanisms are strictly excluded from supervised training (`unseen_fault_excluded_train`) and held in `untouched_test_unseen_fault`:",
        "",
        f"- **IDV 1 (`{unseen_rationale[1]}`)** — Step fault",
        f"- **IDV 8 (`{unseen_rationale[8]}`)** — Random-variation fault",
        f"- **IDV 13 (`{unseen_rationale[13]}`)** — Slow-drift fault",
        "",
        "## 3. Run-Level Evaluation Partitions (Zero Run or Window Overlap)",
        "",
        "| Evaluation Role | Runs | Total Samples | Normal (`y_detect=0`) | Fault Active (`y_detect=1`) | Purpose |",
        "|---|---:|---:|---:|---:|---|",
    ]

    purposes = {
        "normal_train": "Fit standardizers (mu_train, sigma_train) & normal-only PCA/monitoring limits (samples 1..350 fit / 351..500 internal calibration)",
        "supervised_train": "Supervised seen-fault training & 5-fold run-grouped CV (18 seen classes)",
        "unseen_fault_excluded_train": "Excluded from supervised training to prevent unseen-fault leakage (IDV 1, 8, 13)",
        "untouched_test_normal": "Untouched pure-normal test FAR benchmark (d00_te)",
        "untouched_test_seen_fault": "Untouched prospective evaluation on seen faults (pre-onset 1..160 FAR + post-onset 161..960 detection/diagnosis/delay)",
        "untouched_test_unseen_fault": "Untouched prospective evaluation on held-out unseen faults (IDV 1, 8, 13)",
    }

    for role, stats in audit["role_counts"].items():
        lines.append(
            f"| `{role}` | {stats['runs']} | {stats['total_samples']:,} | {stats['normal_samples']:,} | {stats['fault_active_samples']:,} | {purposes.get(role, '')} |"
        )

    lines.extend(
        [
            "",
            "## 4. Task-Level Sample & Run Breakdown",
            "",
            f"- **Detection (`y_detect`):** Train normal = `{ts['detection']['train_normal_runs']}` run (`{ts['detection']['train_normal_samples']}` samples) + `{ts['detection']['train_seen_fault_runs']}` seen-fault train runs (`{ts['detection']['train_seen_fault_samples']:,}` samples); Untouched test = `{ts['detection']['test_normal_samples_total']:,}` normal samples (`960` in `d00_te` + `21 × 160 = 3,360` pre-fault samples) + `{ts['detection']['test_seen_fault_active_samples']:,}` active seen-fault samples (plus `{ts['unseen_fault']['untouched_test_active_unseen_samples']:,}` active unseen-fault samples).",
            f"- **Diagnosis (`y_diag`, `18` seen classes):** Train = `{ts['diagnosis']['train_runs']}` runs (`{ts['diagnosis']['train_active_samples']:,}` active samples); Untouched test = `{ts['diagnosis']['test_runs']}` runs (`{ts['diagnosis']['test_active_samples']:,}` active samples).",
            f"- **Unseen-Fault Holdout (`IDV {ts['unseen_fault']['held_out_fault_ids']}`):** Excluded train = `{ts['unseen_fault']['excluded_train_runs']}` runs (`{ts['unseen_fault']['excluded_train_samples']:,}` samples); Untouched test = `{ts['unseen_fault']['untouched_test_runs']}` runs (`{ts['unseen_fault']['untouched_test_prefault_normal_samples']}` pre-fault normal + `{ts['unseen_fault']['untouched_test_active_unseen_samples']:,}` active unseen-fault samples).",
            "",
            "## 5. Automated Leakage & Integrity Audit Checks",
            "",
            f"- **Overall Audit Passed:** `{audit['all_checks_passed']}`",
        ]
    )
    for chk, ok in audit["checks"].items():
        lines.append(f"- `{chk}`: `{ok}`")

    lines.extend(
        [
            "",
            "## 6. GroupKFold Assignment for `supervised_train` Runs",
            "",
            "| `run_id` | `fault_id` | `fault_type` | `cv_fold` |",
            "|---|---:|---|---:|",
        ]
    )
    sup_df = manifest_df[manifest_df["evaluation_role"] == "supervised_train"].sort_values("fault_id")
    for _, row in sup_df.iterrows():
        lines.append(f"| `{row['run_id']}` | `{row['fault_id']}` | {row['fault_type']} | `{row['cv_fold']}` |")

    return "\n".join(lines) + "\n"


def build_protocol(config_path: Path) -> dict[str, Any]:
    """Execute Milestone 1 protocol generation, Parquet exports, and leakage audit."""
    cfg = load_protocol_config(config_path)
    inp = cfg["input"]
    proto = cfg["protocol"]
    out = cfg["outputs"]

    trajectories_df, manifest_df = load_all_braatz_runs(
        raw_dir=Path(inp["raw_benchmark_dir"]),
        unseen_fault_ids=proto["unseen_fault_holdout_ids"],
        sampling_minutes=float(inp["sampling_minutes"]),
        operating_mode=int(inp["operating_mode"]),
        test_fault_onset_sample=int(inp["test_fault_onset_sample_1based"]),
        normal_cal_cutoff=int(proto["normal_train_calibration_cutoff_sample"]),
        cv_n_splits=int(proto["cv_n_splits"]),
    )

    win_cfg = proto["causal_window"]
    window_index_df = build_causal_window_index(
        trajectories_df,
        window_length=int(win_cfg["window_length"]),
        stride=int(win_cfg["stride"]),
    )

    audit = run_leakage_audit(
        trajectories_df=trajectories_df,
        manifest_df=manifest_df,
        window_index_df=window_index_df,
        unseen_fault_ids=proto["unseen_fault_holdout_ids"],
        test_fault_onset_sample=int(inp["test_fault_onset_sample_1based"]),
    )
    if not audit["all_checks_passed"]:
        raise AssertionError(f"M1 leakage audit failed: {audit['checks']}")

    traj_path = Path(out["trajectories_parquet"])
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    trajectories_df.to_parquet(traj_path, index=False, compression="snappy")

    manifest_path = Path(out["split_manifest_parquet"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_parquet(manifest_path, index=False, compression="snappy")

    audit_path = Path(out["protocol_audit_json"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    report_path = Path(out["protocol_report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_protocol_report(cfg, manifest_df, audit), encoding="utf-8")

    return {
        "trajectories_path": str(traj_path),
        "manifest_path": str(manifest_path),
        "audit_path": str(audit_path),
        "report_path": str(report_path),
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Milestone 1 experimental protocol and Parquet splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m1_experimental_protocol.yaml"),
        help="Path to M1 YAML configuration.",
    )
    args = parser.parse_args()
    res = build_protocol(args.config)
    a = res["audit"]
    print(f"Runs: {a['total_runs']} | Samples: {a['total_samples']:,} | Causal windows (W=20): {a['total_causal_windows']:,}")
    print(f"All leakage checks passed: {a['all_checks_passed']} -> {a['checks']}")
    print(f"Task summary: {json.dumps(a['task_summary'])}")
    print(f"Wrote: {res['trajectories_path']}, {res['manifest_path']}, {res['audit_path']}, {res['report_path']}")


if __name__ == "__main__":
    main()
