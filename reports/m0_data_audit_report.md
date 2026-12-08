# Milestone 0 Data Audit Report — TEP Benchmark & DTU Reference Audit

- **Generated:** 2026-12-08 09:26:39 UTC
- **DTU Metadata Source:** `live_api`
- **DTU Reference DOI:** `10.11583/DTU.13385936.v1`
- **Active Method B Benchmark:** `braatz_tep` (`https://github.com/camaramm/tennessee-eastman-profBraatz`)

> [!WARNING]
> **Simulated Benchmark Disclaimer:** Both the DTU Extended TEP archive and the `braatz_tep` (Chiang, Russell & Braatz, 2001 / Downs & Vogel, 1993) benchmark consist of **simulated benchmark process trajectories** from closed-loop chemical plant simulators—**not** live industrial plant measurements.

## 1. DTU Reference Archive Audit (`10.11583/DTU.13385936.v1`)

- **Total DTU Archive Size:** `142,760,638,021` bytes (`132.96 GiB` / `142.76 GB` across `6` mode `.h5` files + `Readme.html`)
- **Readme Retrieval Status:** `ALREADY_PRESENT` — Found locally (8,493 bytes).

| File ID | Filename | Exact Bytes | Size (GiB) | MD5 | Upper Bound MiB / Fault Run |
|---|---|---:|---:|---|---:|
| `26003087` | `TEP_Mode1.h5` | 23,924,710,848 | 22.282 | `c79ecc6d12a5ccb49caffcd8f531feae` | 1.630 |
| `26003162` | `TEP_Mode2.h5` | 23,897,125,720 | 22.256 | `72ee75fdf6da8e59327f04fd4fd49662` | 1.628 |
| `26003492` | `TEP_Mode3.h5` | 23,921,551,744 | 22.279 | `5f4bf0d87e7f9ff81ee632f84f2d9050` | 1.630 |
| `26024015` | `TEP_Mode4.h5` | 23,219,369,960 | 21.625 | `c1e76a74022230450dc14fe904451236` | 1.582 |
| `26028068` | `TEP_Mode5.h5` | 23,890,304,712 | 22.250 | `8f3c1a1ebeb80ad78089f82a7d521fda` | 1.627 |
| `26034659` | `TEP_Mode6.h5` | 23,907,566,544 | 22.266 | `d01e032a1f3ff9ca3afaa1f74c52e1a6` | 1.629 |
| `26775368` | `Readme.html` | 8,493 | 0.000 | `963359b135036c0b19951929798a8b46` | N/A (Docs) |

## 2. Parsed Official DTU `Readme.html` Structure

- **File Size:** `8,493` bytes (`data\raw\Readme.html`)
- **Document Title:** Extended Tennessee Eastman Simulation Database
- **Authors:** Created by: Christopher Reinartz (ccrein@elektro.dtu.dk, Orcid) and Murat Kulahci (muku@dtu.dk, Orcid)
- **Simulator & License:** `Bathelt, 2015` | `CC0`
- **HDF5 Root Label Datasets:** `['Additional_Meas_Labels', 'Processdata_Labels']`
- **Mode Subgroups (`TEP_Mode{1..6}.h5`):** `['Mode1', 'ModeTransition', 'SingleFault', 'SpVariation']`
- **Outcome Groups:** `['SimulationCompleted', 'SimulationStopped']`
- **Per-Run Datasets:** `['processdata', 'additional_meas', 'economic_data', 'setpoint_init', 'idv_init', 'time_info']`
- **Fault Magnitudes (`IDV1..IDV28`):** `['100%', '75%', '50%', '25%']`
- **Setpoint Ramp Durations (`SP1..SP12`):** `['tRamp_0', 'tRamp_10', 'tRamp_20', 'tRamp_30', 'tRamp_40']`

## 3. Method B Lightweight Benchmark Acquisition (`braatz_tep`)

- **Source URL:** `https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master`
- **Upstream Citation:** Chiang, L. H., Russell, E. L., & Braatz, R. D. (2001). Fault Detection and Diagnosis in Industrial Systems. Springer-Verlag, London. https://doi.org/10.1007/978-1-4471-0347-9 (based on Downs & Vogel, 1993, doi:10.1016/0098-1354(93)80018-I)
- **Fetch Status:** `DOWNLOADED` (Fetched 47 files (26,460,367 bytes).)
- **Files Extracted in `data/raw/tep_benchmark/`:** `47` files (`26,460,367` bytes total)

| File | Exact Bytes | Size (MiB) | SHA-256 |
|---|---:|---:|---|
| `d00.dat` | 416,049 | 0.3968 | `4c3c0b11eefacf93e5d2529e2866d7a625e37aa9153d0f95fae17a6c9e560deb` |
| `d00_te.dat` | 799,680 | 0.7626 | `57d56da4199e3d73582855d810be1d13d931386fd728bf1694798c7b0a03678c` |
| `d01.dat` | 399,840 | 0.3813 | `b0da22ac7561d82b0ba0b48bf87d2b3a8655cb23a3dc37330dd03cdd126c387c` |
| `d01_te.dat` | 799,680 | 0.7626 | `e7e6992fb39664e739fccbc001a1c5d5f7cb21829544f734ca3f282c26f680e5` |
| `d21.dat` | 399,840 | 0.3813 | `f34a9fefffef04ef1f49b3fb74e3def0010cda27a8577d814dd50604e2f8dc09` |
| `d21_te.dat` | 799,680 | 0.7626 | `b6823aa09638cd59cb168bc24f991b6d4d557d8aea62b0b2a87ee67c21ba5a83` |
| `LICENSE` | 3,367 | 0.0032 | `70a00a943dd2ef2a1749e694fca4340b588a9c71764e9860d4854e1362a8030d` |
| `README.md` | 15,845 | 0.0151 | `6b23047252e76b4e55deffce56c7fedfedc04ce607ec9c5165646b992d5692a2` |
| `temain_mod.f` | 35,506 | 0.0339 | `31b83c17f8d52332d6f6fe46d9da3ee7131de2d018bb83945453350bf635c8b6` |

*(Full checksum list for all 47 files recorded in audit manifest; all 44 `.dat` matrices verified via SHA-256.)*

## 4. Verified Schema, Missingness, Sampling & Fault-Onset Audit (`braatz_tep`)

- **`.dat` Files Verified:** `44` files totaling `26,405,649` bytes (`25.18 MiB`)
- **Total Rows & Features:** `31,700` time steps × `52` features (`41` `xmeas_1..41` + `11` `xmv_1..11`, dtype `float64`)
- **Orientation Fix Verified:** `['d00.dat (52, 500) -> (500, 52)']` (raw `d00.dat` is stored transposed `(52, 500)` and normalized to `(500, 52)` on load; all other 43 matrices are `(480, 52)` or `(960, 52)`)
- **Missing Values (`NaN`):** `0` | **Non-Finite (`inf`):** `0`
- **Simulation Runs:** `44` total (`22` train runs `d00..d21`, `22` test runs `d00_te..d21_te`; `2` fault-free, `42` faulty; file overlap = `0`)
- **Run Lengths:** Train `{500: 1, 480: 21}` (`500` = `25.0 h` normal `d00.dat`; `480` = `24.0 h` faulty `d01..d21.dat`); Test `{960: 22}` (`960` = `48.0 h`)
- **Sampling Interval:** `3.0 minutes` (`180 s` = `20.0` samples/hr)
- **Fortran Simulator Verification (`temain_mod.f`):** `{'temain_mod_present': True, 'npts_seconds': 172800, 'sspts_expr': '3600 * 8'}`
- **Exact Fault-Onset Step Index in Test Runs (`d01_te..d21_te`):** Sample **`161`** (1-based; 0-based index `160`), corresponding to **`480 minutes` (`8.0 hours`)** (`SSPTS = 3600 * 8 = 28,800 s` -> `160` pre-fault samples `1..160`, `800` faulty samples `161..960`). In training runs (`d01..d21`), faults are active across all `480` recorded steps (post-1h onset).

### Scope Differences vs. Full DTU Extended Archive (Honest Comparison)

| Dimension | `braatz_tep` (Method B Active Dataset) | Full DTU Extended TEP (`10.11583/DTU.13385936.v1`) |
|---|---|---|
| Operating Modes | **1 mode** (Base Mode 1: 50/50 G/H) | **6 modes** (`TEP_Mode1.h5` .. `TEP_Mode6.h5`) + mode transitions & setpoint ramps |
| Fault Coverage | **21 faults** (`IDV 1..21`) + fault-free (`0`) | **28 faults** (`IDV 1..28`) at 4 magnitudes (`25%, 50%, 75%, 100%`) |
| Runs & Horizon | `44` trajectories (`22` train + `22` test; `480–960` steps) | `500` seeds × `28` faults × `6` modes + aux (`2,000` steps = `100 h`) |
| Storage Footprint | `~25.18 MiB` `.dat` (`~10 MiB` zip) | `132.96 GiB` (`142.76 GB`) |
| Cross-Mode Testing | Not directly available in `braatz_tep` (Mode 1 only) | Supported across Modes 1–6 |
