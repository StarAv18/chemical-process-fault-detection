# Milestone 1 Experimental Protocol & Leakage-Free Partition Report

- **Generated:** 2026-12-08 12:01:06 UTC
- **Dataset:** `braatz_tep` (`data/raw/tep_benchmark`, Operating Mode `1`, `3.0`-minute sampling)
- **Total Trajectories & Time Steps:** `44` runs | `31,700` rows | `30,864` causal trailing windows (`W = 20`, `stride = 1`)

## 1. Label Semantics & Verified Fault Onset

| Column | Definition | Verified Scope |
|---|---|---|
| `is_fault_active` / `y_detect` | Binary fault-detection target (`0` = normal, `1` = fault active) | `0` across all `d00` (`500`) & `d00_te` (`960`); `1` across all `d01..d21` (`480` each); `0` for `samples 1..160` (`0–477 min`) and `1` for `samples 161..960` (`480 min = 8.0 h` onward) in `d01_te..d21_te` |
| `y_diag` | Multi-class fault-diagnosis target (`0` = normal, `1..21` = active fault class) | Set to `0` whenever `is_fault_active == 0` (including pre-fault `1..160` of `dXX_te`); set to `fault_id` only when `is_fault_active == 1` |
| `is_unseen_fault_holdout` | Boolean mask isolating `IDV {1, 8, 13}` | `True` for all samples of `IDV 1, 8, 13` (`train_f01/08/13` excluded from training; `test_f01/08/13` held for unseen-fault evaluation) |

## 2. Unseen-Fault Holdout Selection (Research Question 3)

Three distinct disturbance mechanisms are strictly excluded from supervised training (`unseen_fault_excluded_train`) and held in `untouched_test_unseen_fault`:

- **IDV 1 (`Step disturbance in A/C feed ratio (stream 4)`)** — Step fault
- **IDV 8 (`Random variation in A, B, C feed composition (stream 4)`)** — Random-variation fault
- **IDV 13 (`Slow drift in reaction kinetics`)** — Slow-drift fault

## 3. Run-Level Evaluation Partitions (Zero Run or Window Overlap)

| Evaluation Role | Runs | Total Samples | Normal (`y_detect=0`) | Fault Active (`y_detect=1`) | Purpose |
|---|---:|---:|---:|---:|---|
| `normal_train` | 1 | 500 | 500 | 0 | Fit standardizers (mu_train, sigma_train) & normal-only PCA/monitoring limits (samples 1..350 fit / 351..500 internal calibration) |
| `supervised_train` | 18 | 8,640 | 0 | 8,640 | Supervised seen-fault training & 5-fold run-grouped CV (18 seen classes) |
| `unseen_fault_excluded_train` | 3 | 1,440 | 0 | 1,440 | Excluded from supervised training to prevent unseen-fault leakage (IDV 1, 8, 13) |
| `untouched_test_normal` | 1 | 960 | 960 | 0 | Untouched pure-normal test FAR benchmark (d00_te) |
| `untouched_test_seen_fault` | 18 | 17,280 | 2,880 | 14,400 | Untouched prospective evaluation on seen faults (pre-onset 1..160 FAR + post-onset 161..960 detection/diagnosis/delay) |
| `untouched_test_unseen_fault` | 3 | 2,880 | 480 | 2,400 | Untouched prospective evaluation on held-out unseen faults (IDV 1, 8, 13) |

## 4. Task-Level Sample & Run Breakdown

- **Detection (`y_detect`):** Train normal = `1` run (`500` samples) + `18` seen-fault train runs (`8,640` samples); Untouched test = `4,320` normal samples (`960` in `d00_te` + `21 × 160 = 3,360` pre-fault samples) + `14,400` active seen-fault samples (plus `2,400` active unseen-fault samples).
- **Diagnosis (`y_diag`, `18` seen classes):** Train = `18` runs (`8,640` active samples); Untouched test = `18` runs (`14,400` active samples).
- **Unseen-Fault Holdout (`IDV [1, 8, 13]`):** Excluded train = `3` runs (`1,440` samples); Untouched test = `3` runs (`480` pre-fault normal + `2,400` active unseen-fault samples).

## 5. Automated Leakage & Integrity Audit Checks

- **Overall Audit Passed:** `True`
- `zero_run_overlap_train_vs_test`: `True`
- `zero_run_overlap_excluded_vs_test`: `True`
- `zero_unseen_fault_in_supervised_train`: `True`
- `zero_future_sample_leakage_in_windows`: `True`
- `test_fault_onset_sample_161_exact`: `True`
- `scaler_fit_strictly_on_normal_train`: `True`

## 6. GroupKFold Assignment for `supervised_train` Runs

| `run_id` | `fault_id` | `fault_type` | `cv_fold` |
|---|---:|---|---:|
| `train_f02` | `2` | Step | `2` |
| `train_f03` | `3` | Step | `1` |
| `train_f04` | `4` | Step | `0` |
| `train_f05` | `5` | Step | `4` |
| `train_f06` | `6` | Step | `3` |
| `train_f07` | `7` | Step | `2` |
| `train_f09` | `9` | Random variation | `1` |
| `train_f10` | `10` | Random variation | `0` |
| `train_f11` | `11` | Random variation | `4` |
| `train_f12` | `12` | Random variation | `3` |
| `train_f14` | `14` | Sticking | `2` |
| `train_f15` | `15` | Sticking | `1` |
| `train_f16` | `16` | Unknown | `0` |
| `train_f17` | `17` | Unknown | `4` |
| `train_f18` | `18` | Unknown | `3` |
| `train_f19` | `19` | Unknown | `2` |
| `train_f20` | `20` | Unknown | `1` |
| `train_f21` | `21` | Constant position | `0` |
