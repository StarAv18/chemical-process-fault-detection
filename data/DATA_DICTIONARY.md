# Data Dictionary — TEP Benchmark (`braatz_tep`) & DTU Reference (`10.11583/DTU.13385936.v1`)

> [!NOTE]
> **Verification Provenance:** Matrix shapes, dtypes, missingness, transposition (`d00.dat`), run counts, and fault-onset step index (`161` in `*_te.dat`) in **Section 1** were directly verified on disk from `data/raw/tep_benchmark/`. The DTU HDF5 layout in **Section 2** was directly parsed from `data/raw/Readme.html`. Variable descriptions in **Section 3** match `data/raw/tep_benchmark/README.md` (`teprob.f`) and Downs & Vogel (1993).

## 1. Active Benchmark Dataset Schema (`data/raw/tep_benchmark/`, `braatz_tep`)

| Entity / Column | Verified Type / Shape | Description |
|---|---|---|
| All 44 `.dat` matrices (`d00..d21`, `d00_te..d21_te`) | `31,700` rows × `52` cols (`float64`) | Plain ASCII whitespace-delimited simulation matrices (`0` NaNs, `0` infs) |
| `d00.dat` (Normal Train) | Raw `(52, 500)` → `(500, 52)` | 25 h fault-free closed-loop run at 3-min sampling (stored transposed in raw file) |
| `d01.dat` .. `d21.dat` (Fault Train) | `(480, 52)` each | 24 h faulty trajectories for Faults 1–21 (fault active across all 480 steps) |
| `d00_te.dat` .. `d21_te.dat` (Test) | `(960, 52)` each | 48 h trajectories; in `d01_te..d21_te`, samples `1..160` (`0–8 h`) are normal, fault onset at sample `161` (`8.0 h`) |
| `xmeas_1` .. `xmeas_41` | Columns `0..40` (`float64`) | 41 measured process variables (22 continuous sensors + 19 sampled stream analyzers) |
| `xmv_1` .. `xmv_11` | Columns `41..51` (`float64`) | 11 manipulated variables (actuator valve / flow commands; `XMV(12)` agitator is constant/omitted in standard 52-col benchmark) |

## 2. Official DTU HDF5 Specification (Parsed from `data/raw/Readme.html`)

- **Archive DOI:** `10.11583/DTU.13385936.v1` (`132.96 GiB`, 6 mode `.h5` files, `CC0` license, `Bathelt, 2015` simulator)
- **Root Label Datasets:** `['Additional_Meas_Labels', 'Processdata_Labels']`
- **Mode Groups:** `['Mode1', 'ModeTransition', 'SingleFault', 'SpVariation']` under `Mode1`..`Mode6`
- **Outcome Groups:** `['SimulationCompleted', 'SimulationStopped']` (normal completion vs emergency shutdown)
- **Per-Run Datasets:** `['processdata', 'additional_meas', 'economic_data', 'setpoint_init', 'idv_init', 'time_info']`
- **Fault Magnitudes (`IDV1..IDV28`):** `['100%', '75%', '50%', '25%']`
- **Setpoint Ramps (`SP1..SP12`):** `['tRamp_0', 'tRamp_10', 'tRamp_20', 'tRamp_30', 'tRamp_40']`

## 3. Process Variable Catalog (`XMEAS(1..41)` & `XMV(1..11)`)

| Column | TEP Name / Description | Units | Role |
|---|---|---|---|
| `xmeas_1` | A Feed (stream 1) | kscmh | Process Measurement (`XMEAS`) |
| `xmeas_2` | D Feed (stream 2) | kg/h | Process Measurement (`XMEAS`) |
| `xmeas_3` | E Feed (stream 3) | kg/h | Process Measurement (`XMEAS`) |
| `xmeas_4` | A and C Feed (stream 4) | kscmh | Process Measurement (`XMEAS`) |
| `xmeas_5` | Recycle Flow (stream 8) | kscmh | Process Measurement (`XMEAS`) |
| `xmeas_6` | Reactor Feed Rate (stream 6) | kscmh | Process Measurement (`XMEAS`) |
| `xmeas_7` | Reactor Pressure | kPa gauge | Process Measurement (`XMEAS`) |
| `xmeas_8` | Reactor Level | % | Process Measurement (`XMEAS`) |
| `xmeas_9` | Reactor Temperature | deg C | Process Measurement (`XMEAS`) |
| `xmeas_10` | Purge Rate (stream 9) | kscmh | Process Measurement (`XMEAS`) |
| `xmeas_11` | Product Separator Temperature | deg C | Process Measurement (`XMEAS`) |
| `xmeas_12` | Product Separator Level | % | Process Measurement (`XMEAS`) |
| `xmeas_13` | Product Separator Pressure | kPa gauge | Process Measurement (`XMEAS`) |
| `xmeas_14` | Product Separator Underflow (stream 10) | m3/h | Process Measurement (`XMEAS`) |
| `xmeas_15` | Stripper Level | % | Process Measurement (`XMEAS`) |
| `xmeas_16` | Stripper Pressure | kPa gauge | Process Measurement (`XMEAS`) |
| `xmeas_17` | Stripper Underflow (stream 11) | m3/h | Process Measurement (`XMEAS`) |
| `xmeas_18` | Stripper Temperature | deg C | Process Measurement (`XMEAS`) |
| `xmeas_19` | Stripper Steam Flow | kg/h | Process Measurement (`XMEAS`) |
| `xmeas_20` | Compressor Work | kW | Process Measurement (`XMEAS`) |
| `xmeas_21` | Reactor Cooling Water Outlet Temperature | deg C | Process Measurement (`XMEAS`) |
| `xmeas_22` | Separator Cooling Water Outlet Temperature | deg C | Process Measurement (`XMEAS`) |
| `xmeas_23` | Component A in Reactor Feed (stream 6) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_24` | Component B in Reactor Feed (stream 6) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_25` | Component C in Reactor Feed (stream 6) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_26` | Component D in Reactor Feed (stream 6) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_27` | Component E in Reactor Feed (stream 6) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_28` | Component F in Reactor Feed (stream 6) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_29` | Component A in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_30` | Component B in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_31` | Component C in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_32` | Component D in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_33` | Component E in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_34` | Component F in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_35` | Component G in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_36` | Component H in Purge (stream 9) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_37` | Component D in Product (stream 11) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_38` | Component E in Product (stream 11) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_39` | Component F in Product (stream 11) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_40` | Component G in Product (stream 11) | mol % | Process Measurement (`XMEAS`) |
| `xmeas_41` | Component H in Product (stream 11) | mol % | Process Measurement (`XMEAS`) |
| `xmv_1` | D Feed Flow Valve (stream 2) | % | Manipulated Variable (`XMV`) |
| `xmv_2` | E Feed Flow Valve (stream 3) | % | Manipulated Variable (`XMV`) |
| `xmv_3` | A Feed Flow Valve (stream 1) | % | Manipulated Variable (`XMV`) |
| `xmv_4` | A and C Feed Flow Valve (stream 4) | % | Manipulated Variable (`XMV`) |
| `xmv_5` | Compressor Recycle Valve | % | Manipulated Variable (`XMV`) |
| `xmv_6` | Purge Valve (stream 9) | % | Manipulated Variable (`XMV`) |
| `xmv_7` | Separator Pot Liquid Flow Valve (stream 10) | % | Manipulated Variable (`XMV`) |
| `xmv_8` | Stripper Liquid Product Flow Valve (stream 11) | % | Manipulated Variable (`XMV`) |
| `xmv_9` | Stripper Steam Valve | % | Manipulated Variable (`XMV`) |
| `xmv_10` | Reactor Cooling Water Flow | % | Manipulated Variable (`XMV`) |
| `xmv_11` | Condenser Cooling Water Flow | % | Manipulated Variable (`XMV`) |

## 4. Operating Modes (DTU 6-Mode Spec vs. `braatz_tep` Coverage)

| Mode | G/H Mass Ratio | Production Details & Dataset Coverage |
|---|---|---|
| `Mode 1` | 50 / 50 G/H mass ratio | 7,038 kg/h G + 7,038 kg/h H (Base case; active in braatz_tep benchmark) |
| `Mode 2` | 10 / 90 G/H mass ratio | 1,408 kg/h G + 12,669 kg/h H (DTU extended archive only) |
| `Mode 3` | 90 / 10 G/H mass ratio | 10,000 kg/h G + 1,111 kg/h H (DTU extended archive only) |
| `Mode 4` | 50 / 50 G/H (max rate) | Maximum production rate mode (DTU extended archive only) |
| `Mode 5` | 10 / 90 G/H (max rate) | Maximum production rate mode (DTU extended archive only) |
| `Mode 6` | 90 / 10 G/H (max rate) | Maximum production rate mode (DTU extended archive only) |

## 5. Fault Scenario Catalog (`IDV 1–21` in `braatz_tep`; `IDV 1–28` in DTU Extended TEP)

| Fault ID | Process Disturbance Description | Type | `braatz_tep` Status |
|---:|---|---|---|
| `1` | A/C feed ratio, B composition constant (stream 4) | Step | Included (IDV 1–21) |
| `2` | B composition, A/C ratio constant (stream 4) | Step | Included (IDV 1–21) |
| `3` | D feed temperature (stream 2) | Step | Included (IDV 1–21) |
| `4` | Reactor cooling water inlet temperature | Step | Included (IDV 1–21) |
| `5` | Condenser cooling water inlet temperature | Step | Included (IDV 1–21) |
| `6` | A feed loss (stream 1) | Step | Included (IDV 1–21) |
| `7` | C header pressure loss - reduced availability (stream 4) | Step | Included (IDV 1–21) |
| `8` | A, B, C feed composition (stream 4) | Random variation | Included (IDV 1–21) |
| `9` | D feed temperature (stream 2) | Random variation | Included (IDV 1–21) |
| `10` | C feed temperature (stream 4) | Random variation | Included (IDV 1–21) |
| `11` | Reactor cooling water inlet temperature | Random variation | Included (IDV 1–21) |
| `12` | Condenser cooling water inlet temperature | Random variation | Included (IDV 1–21) |
| `13` | Reaction kinetics | Slow drift | Included (IDV 1–21) |
| `14` | Reactor cooling water valve | Sticking | Included (IDV 1–21) |
| `15` | Condenser cooling water valve | Sticking | Included (IDV 1–21) |
| `16` | Unknown (Downs & Vogel IDV 16) | Unknown | Included (IDV 1–21) |
| `17` | Unknown (Downs & Vogel IDV 17) | Unknown | Included (IDV 1–21) |
| `18` | Unknown (Downs & Vogel IDV 18) | Unknown | Included (IDV 1–21) |
| `19` | Unknown (Downs & Vogel IDV 19) | Unknown | Included (IDV 1–21) |
| `20` | Unknown (Downs & Vogel IDV 20) | Unknown | Included (IDV 1–21) |
| `21` | Stream 4 valve fixed at steady-state position | Constant position | Included (IDV 1–21) |
| `22` | Additional Bathelt et al. (2015) fault IDV 22 | Extended simulator | DTU IDV 22–28 only |
| `23` | Additional Bathelt et al. (2015) fault IDV 23 | Extended simulator | DTU IDV 22–28 only |
| `24` | Additional Bathelt et al. (2015) fault IDV 24 | Extended simulator | DTU IDV 22–28 only |
| `25` | Additional Bathelt et al. (2015) fault IDV 25 | Extended simulator | DTU IDV 22–28 only |
| `26` | Additional Bathelt et al. (2015) fault IDV 26 | Extended simulator | DTU IDV 22–28 only |
| `27` | Additional Bathelt et al. (2015) fault IDV 27 | Extended simulator | DTU IDV 22–28 only |
| `28` | Additional Bathelt et al. (2015) fault IDV 28 | Extended simulator | DTU IDV 22–28 only |

---

## 6. Milestone 1 Processed Parquet Schemas

### A. `data/processed/tep_trajectories.parquet` (`31,700` rows × `66` columns)
| Column | Type | Description |
|---|---|---|
| `run_id` | `string` | Unique simulation trajectory ID (`train_f00`..`train_f21`, `test_f00`..`test_f21`) |
| `source_file` | `string` | Raw source `.dat` filename (`d00.dat` .. `d21_te.dat`) |
| `split_origin` | `string` | `'train_file'` or `'test_file'` |
| `operating_mode` | `int64` | Operating mode (`1` for `braatz_tep`) |
| `fault_id` | `int64` | Simulation fault scenario (`0` normal, `1..21` faults) |
| `sample_idx` | `int64` | 1-based chronological time step (`1..500`, `1..480`, or `1..960`) |
| `time_minutes` | `float64` | Elapsed simulation minutes (`(sample_idx - 1) * 3.0`) |
| `is_fault_active` | `int64` | `1` when fault is physically active (`sample_idx >= 161` in `d01_te..d21_te`, all `480` steps in `d01..d21`); else `0` |
| `y_detect` | `int64` | Binary detection target (`0` normal, `1` abnormal) |
| `y_diag` | `int64` | Multi-class diagnosis target (`0` normal/pre-fault, `1..21` active fault ID) |
| `is_unseen_fault_holdout` | `bool` | `True` for held-out unseen faults (`IDV 1, 8, 13`); else `False` |
| `evaluation_role` | `string` | Mutually exclusive run role (`normal_train`, `supervised_train`, `unseen_fault_excluded_train`, `untouched_test_normal`, `untouched_test_seen_fault`, `untouched_test_unseen_fault`) |
| `sub_segment_role` | `string` | Sub-run normal calibration vs active fault segment tag (`normal_train_fit` `1..350`, `normal_val_internal` `351..500`, `untouched_test_normal_segment`, `fault_active_segment`) |
| `cv_fold` | `int64` | Run-level `GroupKFold` fold (`0..4` for `supervised_train`; `-1` otherwise) |
| `xmeas_1` .. `xmv_11` | `float64` (52 cols) | Process measurements and manipulated variables |

### B. `data/processed/m1_split_manifest.parquet` (`44` rows × `17` columns)
Run-level manifest recording `run_id`, `source_file`, `split_origin`, `operating_mode`, `fault_id`, `fault_type`, `fault_description`, `evaluation_role`, `is_unseen_fault_holdout`, `raw_shape_rows`, `raw_shape_cols`, `was_transposed`, `n_samples`, `n_normal_samples`, `n_fault_active_samples`, `fault_onset_sample_1based`, and `cv_fold`.

