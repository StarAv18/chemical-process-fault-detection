# Final Research Report — Project 02: Physics-Informed Time-Series Learning for Fault Detection and Diagnosis in Chemical Processes

> [!WARNING]
> **Simulation, Physics & Causal Scope Disclaimer:** All experiments evaluate **simulated closed-loop chemical process trajectories** from the Tennessee Eastman Process (TEP) benchmark (`braatz_tep`, Operating Mode 1, `21` faults across `44` runs)—**not** live industrial plant measurements. Process-aware dynamic features (`diff1`, rolling statistics, causal EWMA, and physical differentials such as $\Delta P$ and $\Delta T$) are kept strictly distinct from equation-constrained Physics-Informed Neural Networks (PINNs), and variable-attribution maps (`PCA Q`, `Temporal AE`, `SHAP`) represent **statistical associations**, not proven causal root causes.

---

## 1. Motivation & Research Questions

Chemical plants are tightly coupled, closed-loop multivariate systems governed by mass/energy conservation and recycle loops. When a disturbance occurs, feedback PID controllers adjust manipulated variables (`XMV`) to hold process measurements (`XMEAS`) near target setpoints—masking incipient faults in univariate charts while inducing correlated shifts elsewhere in the plant. This project investigates four research questions under **strictly zero temporal, run-level, or scaler leakage**:

- **RQ1 (Operational Detection Trade-Off):** How do classical multivariate statistics (`PCA T^2 / Q`), unsupervised ML (`Isolation Forest`, `One-Class SVM`), temporal bottleneck autoencoders (`MLPRegressor`), and calibrated supervised hybrids compare on **untouched normal False Alarm Rate (FAR / events per 100h)** versus **Detection Delay** after fault onset (`sample 161 = 8.0 h`)?
- **RQ2 (Fault Diagnosis & Probability Calibration):** With strictly causal within-run dynamic features (`diff1`, rolling windows, EWMA, physical differentials), how accurately can ensembles classify `18` seen fault types (`Macro-F1`, `Balanced Accuracy`, `Brier Score`, `ECE`), and which disturbance regimes drive residual confusion?
- **RQ3 (Unseen-Fault Generalization):** When three distinct fault mechanisms (**IDV 1** step, **IDV 8** random variation, **IDV 13** slow kinetics drift) are strictly excluded from supervised training, how reliably do normal-only vs. closed-set supervised detectors flag them?
- **RQ4 (Statistical Fault Localization):** Do unsupervised reconstruction residuals (`PCA Q`, `Temporal AE`) and `SHAP` attributions recover physically meaningful process pathways on `IDV [1, 4, 8, 13, 15]`, and where do closed-loop control and unseen-fault mismatch limit causal interpretation?

---

## 2. Data Audit & Leakage-Free Experimental Protocol (M0–M1)

- **DTU Reference vs. Active `braatz_tep` Benchmark:** Auditing DTU `10.11583/DTU.13385936.v1` via Figshare API + user-provided `Readme.html` (`8,493` B) confirmed a `132.96 GiB` archive across six monolithic `21.6–22.3 GiB` HDF5 containers (`TEP_Mode1.h5`..`TEP_Mode6.h5`). Following **Method B**, we acquired the peer-reviewed Chiang, Russell & Braatz (2001) `braatz_tep` benchmark (`47` files, `26.46 MB`), normalized `d00.dat`'s raw `(52, 500)` transposed layout to `(500, 52)`, and verified `31,700` rows × `52` `float64` features (`41` `XMEAS` + `11` `XMV`, `3.0`-minute sampling = `20` samples/hr, `0` NaNs, `0` infs).
- **Exact Fault-Onset & Partition Contract:** Confirmed in `temain_mod.f` (`NPTS = 172800`, `SSPTS = 3600 * 8`): test fault runs `d01_te..d21_te` operate normally for `samples 1..160` (`0–477` min) with fault onset at **sample `161` (`480` min = `8.0` h)**.
- **Zero-Leakage Enforcement (`all_checks_passed: true`):**
  - `normal_train` (`d00`, `500` samples; `1..350` fit / `351..500` internal normal calibration) fits all scalers, PCA limits, anomaly detectors, and thresholds.
  - `supervised_train` (`18` seen faults, `8,640` active samples) excludes `IDV [1, 8, 13]` (`3` train runs, `1,440` samples).
  - Untouched test set comprises `d00_te` (`960` normal) + pre-fault `1..160` (`3,360` normal) = **`4,320` normal test samples (`216.0` operating hours)**, `14,400` active seen-fault samples (`18` runs), and `2,400` active unseen-fault samples (`3` runs).

---

## 3. Cross-Paradigm Detection Comparison (M2–M5b, `c = 3` Persistence)

All detectors were evaluated identically using a causal `3`-consecutive-sample (`9`-minute) confirmation filter across `216.0` untouched normal hours and `21` faulty test runs:

| Milestone | Detector | Training Regime | Normal FAR (%) | Events / 100h | Seen Recall (%) | Seen Delay (min) | Unseen (`1,8,13`) Recall (%) | Unseen Delay (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| M2 | Univariate Shewhart | Normal-only (`52`) | 3.31% | 11.57 | 49.47% | 122.8 | 97.29% | 59.0 |
| M2 | PCA Hotelling $T^2$ | Normal-only (`52`) | **0.07%** | **0.93** | 47.36% *(17/18)* | 321.4 | 96.96% | 70.0 |
| M2 | PCA $Q$ (SPE) | Normal-only (`52`) | 1.69% | 19.91 | 61.58% | 56.5 | 96.96% | 58.0 |
| M2 | PCA Combined ($T^2 \lor Q$) | Normal-only (`52`) | 2.04% | 22.22 | 64.85% | 55.7 | **97.58%** | 58.0 |
| M3 | Isolation Forest | Normal-only (`208`) | 1.81% | 7.41 | 37.02% | 213.8 | 87.04% | 68.0 |
| M3 | One-Class SVM (RBF) | Normal-only (`208`) | 20.97% | 64.35 | 85.62% | 29.2 | 99.04% | **2.0** |
| M3 | Random Forest (Binary) | Supervised balanced (`208`) | 49.70% | 70.83 | 95.43% | 6.2 | 99.92% | **2.0** |
| M3 | XGBoost (Binary) | Supervised balanced (`208`) | 68.96% | 69.44 | **97.12%** | **1.8** | 99.54% | 11.0 |
| M4 | Temporal Autoencoder (`W=20`) | Normal-only (`1,040`) | 9.05% | 20.83 | 78.33% | 55.7 | 97.25% | 66.0 |
| M4b | Stage 1: EWMA-PCA + IForest | Normal-only (`437`) | 1.44% | 11.11 | 66.17% | 334.3 | 97.08% | 70.0 |
| M4b | Stage 2: Calibrated XGBoost | Supervised calibrated (`437`) | 1.06% | 4.17 | 32.94% | 165.2 | 63.38% | 128.0 |
| M4b | **Two-Stage Hybrid Gate** | **Hybrid Normal + Calibrated (`437`)** | 2.55% | 14.35 | **69.20%** | **109.2** | 97.08% | **70.0** |
| M5b | **Calibrated Multi-Paradigm Stack** | **Hybrid 4-Paradigm Stack (`437`)** | **1.30%** | **5.09** | 62.36% *(18/18)* | 239.8 | 96.00% *(3/3)* | 72.0 |

**Key Takeaways (RQ1 & RQ3):**
1. **Supervised Boundary Inflation vs. Calibrated Stacking:** Uncalibrated `class_weight="balanced"` XGBoost achieved `97.12%` seen recall but generated **`68.96%` normal FAR (`150` events / `216` h)** due to `1:17.28` imbalance and normal-overlapping faults (`IDV 3, 9, 15`). Calibrating Stage 2 strictly on `normal_val` (`d00` `351..500`, `0.9992` floor) cut supervised FAR **65× to `1.06%`** (`4.17` events/100h), and `M4b Two-Stage` achieved `2.55%` normal FAR (`14.35` events/100h) with `69.20%` seen recall.
2. **Tighter Low-FAR Multi-Paradigm Stacking (`M5b`):** By normalizing continuous excess scores across **EWMA-PCA (`0.25`) + Isolation Forest (`0.30`) + Temporal AE (`0.20`) + Supervised XGBoost Logits (`0.25`)** against `d00 351..500` (`guard_band = 1.15`, `stack_thresh = 1.0213`), **M5b meets the strict `<= 1.5%` industrial FAR target at `1.30%` (`0.21%` on `d00_te`) and cuts alarm bursts nearly 3× further to `5.09` events/100h (`11` events / `216` h)**—while still detecting **`18/18` (`100%`) seen faults** (`62.36%` recall) and **`3/3` (`100%`) unseen faults** (`96.00%` recall, `72.0` min delay).
3. **Temporal Autoencoder Advantage on Masked Faults:** On `IDV 3, 9, 15`, M4 Temporal AE (`W=20`) reached **`22.38%` mean recall** (vs. `5.33%` for M2 PCA and `7.08%` for M3 IForest), demonstrating that multi-step reconstruction captures temporal valve/drift structure invisible to single snapshots—though high input dimensionality (`1,040` on `331` normal windows) elevated solo FAR to `9.05%`. Under M5b's tight `1.30%` FAR ceiling, hard-fault recall sits at `5.08%` (`IDV 15: 11.38%`) vs `8.29%` in M4b (`2.55%` FAR).

---

## 4. Fault Diagnosis, Probability Calibration & Open-Set Rejection (M3–M5b, 18 Seen Classes)

Evaluated on `14,400` active seen-fault test samples (`18` runs × `800` steps from `sample 161..960`):

| Model | Features | Step Macro-F1 | Balanced Accuracy | Brier Score | ECE (10-bin) | Run-Level Accuracy |
|---|---|---:|---:|---:|---:|---:|
| M3 Random Forest | `208` causal | 0.7826 | 0.7823 | — | — | — |
| M3 XGBoost | `208` causal | 0.8057 | 0.8036 | — | — | — |
| M4b Ensemble (XGB+ET+RF, raw) | `437` causal + EWMA + phys | 0.8047 | 0.8067 | 0.24997 | 0.07575 | — |
| M4b Ensemble (`W=5` causal smooth) | `437` causal + EWMA + phys | 0.8071 | 0.8088 | 0.24930 | 0.07349 | **88.89% (`16/18`, F1 `0.8611`)** |
| M5b Re-Weighted Ensemble (raw) | `437` + cluster weights | 0.8251 | 0.8223 | 0.23845 | 0.08647 | — |
| M5b Calibrated (`T=0.7769` OOF) | `437` + cluster weights + OOF `T` | 0.8251 | 0.8223 | 0.23119 | 0.05502 | — |
| **M5b Calibrated + Smoothed (`W=8`)** | **`437` + cluster weights + `T` + `W=8`** | **0.8287** | **0.8255** | **0.22884** | **0.04336** | **88.89% (`16/18`, F1 `0.8611`)** |

- **Cluster Re-Weighting & Temperature Calibration Impact:** Boosting confused clusters `{3, 9, 15}` (`2.0×`) and `{10, 16}` (`1.5×`) plus regularized `colsample_bynode=0.50` raised test **Macro-F1 by `+2.16` pp (`0.8071 -> 0.8287`)**, yielding `cluster {3,9,15} F1 = 0.3155` and `cluster {10,16} F1 = 0.6170`. Fitting 3-fold chronological OOF temperature scaling (`T = 0.77694`) inside `supervised_train` corrected tree-ensemble underconfidence (`OOF ECE: 0.09914 -> 0.05281`) and cut untouched test **ECE by `41.0%` (`0.07349 -> 0.04336`)** and **Brier Score by `8.2%` (`0.24930 -> 0.22884`)**.
- **Open-Set Selective Prediction (`IDV [1, 8, 13]` vs. `18` Seen Faults):** Using calibrated smoothed maximum class probability ($\max_c p_c$), M5b achieves **Open-Set `AUROC = 0.8142`** (`mean seen max_prob = 0.8157` vs `mean unseen = 0.5655`). At the OOF-calibrated 90%-coverage threshold ($\tau_{\text{OOF}} = 0.3663$), seen coverage is `94.24%` (`85.55%` accuracy); at $\tau = 0.70$, selective seen accuracy reaches **`98.20%` (`72.35%` coverage, `0.8452` Macro-F1)** while rejecting **`66.25%`** of unseen `IDV [1, 8, 13]` steps (and **`98.75%`** at $\tau = 0.90$). See [m5b_final_reliability_gains.png](figures/m5b_final_reliability_gains.png).

---

## 5. Fault-Regime Robustness & Statistical Localization (M4–M5)

| Physical Fault Regime (Fault IDs) | M2 PCA ($T^2 \lor Q$) Recall | M3 IForest Recall | M4b Two-Stage Recall | Operational Insight |
|---|---:|---:|---:|---|
| Step Disturbances (`IDV 1–7`) | 75.79% | 50.36% | **84.36%** | EWMA + Stage 2 gains +8.6 pp over PCA while keeping `2.55%` FAR |
| Random Variation (`IDV 8–12`) | **67.77%** | 52.58% | 67.67% | Comparable to PCA with fewer alarm bursts/100h |
| Slow Kinetic Drift (`IDV 13`) | **95.25%** | 94.50% | 95.12% | Strong long-horizon drift detection across normal-only gates |
| Sticking / Other (`IDV 14–21`) | 61.94% | 27.20% | **64.11%** | Captures sticking/unknown dynamics slightly better than static PCA |
| Hard Closed-Loop Masked (`IDV 3, 9, 15`) | 5.33% | 7.08% | **8.29%** | Still challenging under `<= 2.55%` FAR; M4 Temporal AE reaches `22.38%` |
| Unseen Holdouts (`IDV 1, 8, 13`) | **97.58%** | 87.04% | 97.08% | Normal-only gates retain near-complete sensitivity to novel faults |

**Statistical Localization Summary (RQ4 — Associations Only):**
- **IDV 4** (reactor CW inlet temp): `PCA Q` (`37.6%`), `Temporal AE` (`50.5%`), and `XGBoost SHAP` (`85.4%`) all identify `xmv_10` (Reactor Cooling Water Flow)—reflecting PID controller compensation.
- **IDV 1** (unseen A/C feed ratio step): `Temporal AE` identifies `xmeas_1` (`24.8%`) and `xmv_3` (`24.6%`); closed-set `XGBoost SHAP` points downstream to `xmv_9` (`26.7%`) via closest seen match.
- **IDV 8 & IDV 13:** `Temporal AE` highlights coupled pressures (`xmeas_7, xmeas_13, xmeas_16`); `SHAP` highlights `xmeas_10` (`13.7%`) / `xmeas_16` (`12.1%`).

---

## 6. Explicit Scope, Limitations & Future Work

1. **Single Operating Mode (`Mode 1`) Only:** `braatz_tep` covers Mode 1 (`50/50` G/H) across `21` faults and `44` runs (`1` train + `1` test trajectory per fault). Generalization across **Modes 2–6**, setpoint ramps, `IDV 22–28`, and multi-seed variance (`500` seeds) in the `132.96 GiB` DTU archive remains unverified here.
2. **Simulated Process Data:** Closed-loop Fortran/Bathelt simulator trajectories lack real sensor drift, missing telemetry, and unmodeled plant maintenance events.
3. **Statistical vs. Causal Attribution:** Residual contributions and SHAP values capture statistical dependence; true root-cause isolation requires causal discovery, signed digraphs, or first-principles state observers.

*(Synthesis Figures: [m5_master_architecture_comparison.png](figures/m5_master_architecture_comparison.png), [m5b_final_reliability_gains.png](figures/m5b_final_reliability_gains.png); Full Reports: [m0](m0_data_audit_report.md), [m1](m1_experimental_protocol.md), [m2](m2_classical_baselines_report.md), [m3](m3_ml_detection_diagnosis_report.md), [m4](m4_temporal_and_localization_report.md), [m4b](m4b_reliability_upgrade_report.md).)*
