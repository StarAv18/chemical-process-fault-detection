# Data Directory Guide (`data/`)

> [!IMPORTANT]
> **Simulated Benchmark Process Data:** Both the DTU Extended TEP reference (`10.11583/DTU.13385936.v1`, Reinartz et al., 2021) and the active Method B benchmark (`braatz_tep`, Chiang, Russell & Braatz, 2001 / Downs & Vogel, 1993) consist of **simulated benchmark process trajectories** generated from closed-loop chemical plant simulators—**not** live industrial plant measurements.

## Directory Layout

- `data/raw/` — Immutable source artifacts:
  - `dtu_13385936_metadata.json`: Cached DTU Figshare API metadata (`132.96 GiB` across 6 `.h5` files + `Readme.html`).
  - `Readme.html` (`8,493` bytes): Official DTU HDF5 documentation downloaded by user and parsed by `src/m0_data_audit.py`.
  - `tep_benchmark/` (`47` files, `26,460,367` bytes total; gitignored): Canonical `braatz_tep` dataset fetched via `urllib.request` from `https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master` (`d00.dat`..`d21.dat`, `d00_te.dat`..`d21_te.dat`, `README.md`, `LICENSE`, `temain_mod.f`).
- `data/interim/` — Run-indexed Parquet extracts and standardized schemas (Milestone 1).
- `data/processed/` — Windowed tensors/tables and train-fitted scaler artifacts (Milestone 1+, strictly zero run/temporal leakage).
- `data/DATA_DICTIONARY.md` — Verified schema, DTU `Readme.html` structure, 52 variable definitions, 6 modes, and fault catalog.

## Active Method B Dataset Provenance & Scope (`braatz_tep`)

- **Source URL:** `https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master`
- **Citation:** Chiang, L. H., Russell, E. L., & Braatz, R. D. (2001). *Fault Detection and Diagnosis in Industrial Systems.* Springer-Verlag, London (`doi:10.1007/978-1-4471-0347-9`), based on Downs & Vogel (1993, `doi:10.1016/0098-1354(93)80018-I`).
- **Exact Footprint & Checksums:** `44` `.dat` matrices totaling `26,405,649` bytes (`25.18 MiB`), `31,700` total time steps × `52` `float64` features (`41` `xmeas_1..41` + `11` `xmv_1..11`), `0` NaNs, `0` infs. Key SHA-256 digests (`d00.dat`: `4c3c0b11...e560deb`, `d00_te.dat`: `57d56da4...03678c`, `d01_te.dat`: `e7e6992f...f680e5`, `temain_mod.f`: `31b83c17...35c8b6`) are logged in `reports/m0_data_audit_report.md`.
- **Scope Caveat vs. DTU Archive:** `braatz_tep` covers **Operating Mode 1 only** (50/50 G/H base case), **21 faults** (`IDV 1..21`), and **1 train + 1 test trajectory per fault** (`44` runs total, `480–960` steps at 3-min sampling), whereas the `132.96 GiB` DTU archive covers 6 modes, 28 faults × 4 magnitudes × 500 seeds, and setpoint/mode-transition ramps (`2,000` steps = 100 h). Cross-mode claims must not be overstated on `braatz_tep`.
