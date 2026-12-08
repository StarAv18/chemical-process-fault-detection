# Milestone 4b Report — Multi-Horizon EWMA & Calibrated Two-Stage Reliability Upgrade

- **Generated:** 2026-12-08 13:03:54 UTC
- **Feature Space:** `437` strictly causal within-run features (`52` raw + `diff1` + `W=10,20` rolling mean/std + `EWMA(span=15)` + `7` TEP physical differentials)
- **Calibration Gate:** Thresholds calibrated strictly on `normal_train` (`d00` `1..350` fit -> `351..500` val): Stage-1 IForest cutoff = `0.5144`, Stage-2 Calibrated XGB cutoff = `0.9992`

## 1. Before-vs-After Detection Reliability (`c = 3` Persistence, `4,320` Normal Test Steps)

| System | Normal FAR (%) | Events/100h | Seen Recall (%) | Seen Delay (min) | Unseen (`1,8,13`) Recall (%) | Unseen Delay (min) |
|---|---:|---:|---:|---:|---:|---:|
| M2 PCA ($T^2 \lor Q$) | 2.04% | 22.22 | 64.85% | 55.7 | 97.58% | 58.0 |
| M3 XGBoost Binary (uncalibrated) | 68.96% | 69.44 | 97.12% | 1.8 | 99.54% | 11.0 |
| M4b Stage 1 (EWMA-PCA + IForest) | 1.44% | 11.11 | 66.17% | 334.3 | 97.08% | 70.0 |
| M4b Stage 2 (Calibrated XGB) | 1.06% | 4.17 | 32.94% | 165.2 | 63.38% | 128.0 |
| **M4b Two-Stage Hybrid Gate** | **2.55%** | **14.35** | **69.20%** | **109.2** | **97.08%** | **70.0** |

## 2. Hard-Fault (`IDV 3, 9, 15`) & Unseen-Fault (`IDV 1, 8, 13`) Spotlight (Two-Stage Gate)

| Fault ID | Unseen Holdout | Two-Stage Recall (%) | Two-Stage Delay (steps / min) |
|---:|:---:|---:|---|
| `IDV 1` | Yes | 99.12% | 7 / 21.0 min |
| `IDV 8` | Yes | 97.00% | 24 / 72.0 min |
| `IDV 13` | Yes | 95.12% | 39 / 117.0 min |
| `IDV 3` | No | 10.38% | 0 / 0.0 min |
| `IDV 9` | No | 4.88% | 91 / 273.0 min |
| `IDV 15` | No | 9.62% | 79 / 237.0 min |

## 3. 18-Class Diagnosis Ensemble & Calibration Upgrade (`14,400` Test Steps)

- **Internal Chronological Blocked Val (`1..360` $\rightarrow$ `381..480`):** Ensemble Raw Macro-F1 = `0.8385`, Smoothed (`W=5`) Macro-F1 = `0.8450`

| Model | Macro-F1 | Balanced Accuracy | Multiclass Brier Score | ECE (10-bin) |
|---|---:|---:|---:|---:|
| M3 XGBoost (208 feat, step-level) | 0.8057 | 0.8036 | — | — |
| M4b Ensemble (437 feat, raw step) | 0.8047 | 0.8067 | 0.24997 | 0.07575 |
| **M4b Ensemble (`W=5` causal smooth)** | **0.8071** | **0.8088** | **0.24930** | **0.07349** |
| **M4b Run-Level Mean-Prob Diagnosis (`18` runs)** | **0.8611** | **0.8889** | — | — |

## 4. Diagnostic Figure

- [m4b_before_after_comparison.png](figures/m4b_before_after_comparison.png)
