# Milestone 3 Report — Process-Aware ML Detection & 18-Class Fault Diagnosis

- **Generated:** 2026-12-08 12:41:48 UTC
- **Feature Set:** `208` strictly causal within-run features (`52` raw + `diff1` + `rolling_mean(10)` + `rolling_std(10)`)
- **Detection Confirmation Rule:** `3` consecutive samples (`9` min) — identical to M2
- **Unseen-Fault Holdout (`IDV [1, 8, 13]`):** Strictly excluded from all supervised training (`detection` and `diagnosis`)

## 1. Task A — Normal FAR & Detection Performance Comparison (M2 vs. M3, `c = 3`)

| Model | Regime | Normal FAR (%) | Normal Events/100h | Seen Recall (%) | Seen Mean Delay (min) | Unseen (`1,8,13`) Recall (%) | Unseen Delay (min) |
|---|---|---:|---:|---:|---:|---:|---:|
| M2 Univariate Shewhart | Normal-only | 3.31% | 11.57 | 49.47% | 122.8 | 97.29% | 59.0 |
| M2 PCA ($T^2 \lor Q$) | Normal-only | 2.04% | 22.22 | 64.85% | 55.7 | 97.58% | 58.0 |
| M3 Isolation Forest | Normal-only | 1.81% | 7.41 | 37.02% | 213.8 | 87.04% | 68.0 |
| M3 One-Class SVM | Normal-only | 20.97% | 64.35 | 85.62% | 29.2 | 99.04% | 2.0 |
| M3 Random Forest (bin) | Supervised (18 seen) | 49.70% | 70.83 | 95.43% | 6.2 | 99.92% | 2.0 |
| M3 XGBoost (bin) | Supervised (18 seen) | 68.96% | 69.44 | 97.12% | 1.8 | 99.54% | 11.0 |

### Hard-Fault (`IDV 3, 9, 15`) & Unseen-Fault (`IDV 1, 8, 13`) Detection Spotlight

| Fault ID | Unseen Holdout | PCA $T^2 \lor Q$ Recall | IForest Recall | OCSVM Recall | RF (bin) Recall | XGB (bin) Recall |
|---:|:---:|---:|---:|---:|---:|---:|
| `IDV 1` | Yes | 99.62% | 70.12% | 99.75% | 99.75% | 99.62% |
| `IDV 8` | Yes | 97.88% | 96.50% | 99.50% | 100.00% | 100.00% |
| `IDV 13` | Yes | 95.25% | 94.50% | 97.88% | 100.00% | 99.00% |
| `IDV 3` | No | 3.88% | 7.88% | 53.12% | 86.12% | 92.38% |
| `IDV 9` | No | 3.38% | 3.38% | 54.25% | 81.25% | 89.38% |
| `IDV 15` | No | 8.75% | 10.00% | 41.88% | 63.25% | 77.12% |

## 2. Task B — Supervised 18-Class Fault Diagnosis (`y_diag`, 14,400 Active Test Samples)

- **Internal Chronological Blocked Validation (`supervised_train` `1..360` $\rightarrow$ `381..480`):** RF Macro-F1 = `0.7992`, XGBoost Macro-F1 = `0.7974`

| Classifier | Untouched Seen-Fault Macro-F1 | Balanced Accuracy | Sample Accuracy |
|---|---:|---:|---:|
| Random Forest (18-class) | 0.7826 | 0.7823 | 0.7823 |
| XGBoost (18-class) | 0.8057 | 0.8036 | 0.8036 |

### Open-Set Confidence Rejection Behavior (`XGBoost`, Seen vs. Unseen `IDV [1, 8, 13]`)

| Max-Softmax Confidence Threshold $\tau$ | Seen-Fault Rejection Rate (%) | Unseen-Fault (`IDV 1, 8, 13`) Rejection Rate (%) |
|---:|---:|---:|
| 0.50 | 11.44% | 28.08% |
| 0.70 | 25.10% | 46.79% |
| 0.80 | 29.30% | 57.83% |

## 3. Diagnostic Figures

- [m3_detection_tradeoff_far_vs_delay.png](figures/m3_detection_tradeoff_far_vs_delay.png)
- [m3_diagnosis_confusion_matrix.png](figures/m3_diagnosis_confusion_matrix.png)
