# Milestone 2 Report — Classical Statistical Process Monitoring Baselines

- **Generated:** 2026-12-08 12:22:15 UTC
- **Scaler & PCA Fit Scope:** Strictly `normal_train` (`500` samples of `d00`, zero test/fault leakage)
- **PCA Retained Components:** `31` / `52` PCs explaining `90.23%` variance
- **Control Limits (`alpha = 0.01`):** $T^2_{0.01}$ = `57.019`, $Q_{0.01}$ = `11.636`
- **Event Confirmation Rule:** `Univariate: >= 2 vars > +/-3.0 sigma for 3 consecutive steps; PCA: > limit for 3 consecutive steps`

## 1. Internal Normal Calibration (`d00`: Fit `1..350` -> Val `351..500`)

| Detector | Val `351..500` FAR (%) | Val Events / 100 h |
|---|---:|---:|
| `alarm_univariate_raw` | 12.00% | 93.33 |
| `alarm_univariate_confirmed` | 4.00% | 40.00 |
| `alarm_pca_t2_raw` | 0.00% | 0.00 |
| `alarm_pca_t2_confirmed` | 0.00% | 0.00 |
| `alarm_pca_q_raw` | 22.00% | 240.00 |
| `alarm_pca_q_confirmed` | 4.00% | 53.33 |
| `alarm_pca_combined_raw` | 22.00% | 240.00 |
| `alarm_pca_combined_confirmed` | 4.00% | 53.33 |

## 2. Untouched Normal False-Alarm Burden (`d00_te` + Pre-Fault `1..160`)

| Detector | `d00_te` FAR (%) | `d00_te` Events/100h | All Normal Test (`4,320` steps) FAR (%) | All Normal Test Events/100h |
|---|---:|---:|---:|---:|
| `alarm_univariate_raw` | 10.73% | 68.75 | 7.04% | 53.70 |
| `alarm_univariate_confirmed` | 5.83% | 14.58 | 3.31% | 11.57 |
| `alarm_pca_t2_raw` | 2.92% | 43.75 | 1.76% | 26.85 |
| `alarm_pca_t2_confirmed` | 0.21% | 2.08 | 0.07% | 0.93 |
| `alarm_pca_q_raw` | 15.00% | 164.58 | 13.43% | 164.81 |
| `alarm_pca_q_confirmed` | 2.71% | 31.25 | 1.69% | 19.91 |
| `alarm_pca_combined_raw` | 17.71% | 193.75 | 14.93% | 181.02 |
| `alarm_pca_combined_confirmed` | 3.44% | 31.25 | 2.04% | 22.22 |

## 3. Fault Detection Performance: Seen (`18` faults) vs. Unseen (`IDV [1, 8, 13]`)

| Group | Detector | Runs Detected | Mean Recall (%) | Mean MDR (%) | Mean Delay (samples / min) |
|---|---|---:|---:|---:|---|
| Seen Faults (18) | `univariate_confirmed` | 18/18 | 49.47% | 50.53% | 40.9 / 122.8 min |
| Seen Faults (18) | `pca_t2_confirmed` | 17/18 | 47.36% | 52.64% | 107.1 / 321.4 min |
| Seen Faults (18) | `pca_q_confirmed` | 18/18 | 61.58% | 38.42% | 18.8 / 56.5 min |
| Seen Faults (18) | `pca_combined_confirmed` | 18/18 | 64.85% | 35.15% | 18.6 / 55.7 min |
| Unseen Holdouts (1, 8, 13) | `univariate_confirmed` | 3/3 | 97.29% | 2.71% | 19.7 / 59.0 min |
| Unseen Holdouts (1, 8, 13) | `pca_t2_confirmed` | 3/3 | 96.96% | 3.04% | 23.3 / 70.0 min |
| Unseen Holdouts (1, 8, 13) | `pca_q_confirmed` | 3/3 | 96.96% | 3.04% | 19.3 / 58.0 min |
| Unseen Holdouts (1, 8, 13) | `pca_combined_confirmed` | 3/3 | 97.58% | 2.42% | 19.3 / 58.0 min |

## 4. Per-Fault Breakdown (`pca_combined_confirmed` vs. `univariate_confirmed`)

| Fault ID | Unseen Holdout | Univariate Delay (steps) | Univariate MDR (%) | PCA $T^2 \lor Q$ Delay (steps) | PCA $T^2 \lor Q$ MDR (%) | PCA $T^2 \lor Q$ Recall (%) |
|---:|:---:|---:|---:|---:|---:|---:|
| `IDV 1` | Yes | 5 | 0.62% | 3 | 0.38% | 99.62% |
| `IDV 2` | No | 12 | 1.50% | 10 | 1.25% | 98.75% |
| `IDV 3` | No | 26 | 93.75% | 3 | 96.12% | 3.88% |
| `IDV 4` | No | 14 | 89.25% | 2 | 0.25% | 99.75% |
| `IDV 5` | No | 2 | 72.12% | 2 | 71.00% | 29.00% |
| `IDV 6` | No | 2 | 0.25% | 2 | 0.25% | 99.75% |
| `IDV 7` | No | 2 | 45.50% | 2 | 0.25% | 99.75% |
| `IDV 8` | Yes | 10 | 2.00% | 17 | 2.12% | 97.88% |
| `IDV 9` | No | 0 | 94.88% | 4 | 96.62% | 3.38% |
| `IDV 10` | No | 10 | 44.00% | 0 | 35.12% | 64.88% |
| `IDV 11` | No | 7 | 68.88% | 7 | 26.12% | 73.88% |
| `IDV 12` | No | 8 | 1.75% | 4 | 1.12% | 98.88% |
| `IDV 13` | Yes | 44 | 5.50% | 38 | 4.75% | 95.25% |
| `IDV 14` | No | 2 | 21.25% | 1 | 0.12% | 99.88% |
| `IDV 15` | No | 93 | 84.62% | 93 | 91.25% | 8.75% |
| `IDV 16` | No | 31 | 54.00% | 16 | 40.87% | 59.13% |
| `IDV 17` | No | 32 | 30.25% | 19 | 3.50% | 96.50% |
| `IDV 18` | No | 16 | 9.88% | 77 | 10.00% | 90.00% |
| `IDV 19` | No | 143 | 98.25% | 10 | 78.62% | 21.38% |
| `IDV 20` | No | 79 | 43.38% | 82 | 36.50% | 63.50% |
| `IDV 21` | No | 258 | 56.00% | 0 | 43.62% | 56.38% |

## 5. Hard / Subtle Fault Spotlight (`IDV 3`, `IDV 9`, `IDV 15`)

In TEP literature, `IDV 3` (D feed temperature step), `IDV 9` (D feed temperature random variation), and `IDV 15` (condenser cooling water valve sticking) are notoriously subtle in static single-snapshot projections because closed-loop controllers compensate rapidly without large steady-state mean shifts:

- **IDV 3:** PCA $T^2 \lor Q$ recall = `3.88%` (MDR `96.12%`, delay = `3.0` steps), Univariate recall = `6.25%` (MDR `93.75%`).
- **IDV 9:** PCA $T^2 \lor Q$ recall = `3.38%` (MDR `96.62%`, delay = `4.0` steps), Univariate recall = `5.12%` (MDR `94.88%`).
- **IDV 15:** PCA $T^2 \lor Q$ recall = `8.75%` (MDR `91.25%`, delay = `93.0` steps), Univariate recall = `15.38%` (MDR `84.62%`).

## 6. Diagnostic Figures

- [m2_normal_pca_t2_q_trajectory.png](figures/m2_normal_pca_t2_q_trajectory.png)
- [m2_per_fault_detection_delay.png](figures/m2_per_fault_detection_delay.png)
