# Milestone 4 Report — Temporal Autoencoder & Variable-Attribution Fault Localization

- **Generated:** 2026-12-08 12:52:16 UTC
- **Architecture:** Symmetric Bottleneck `MLPRegressor` (`1,040 -> [128, 32, 128] -> 1,040`, `W = 20` causal steps = `60` min)
- **Train & Calibration:** Fitted strictly on `normal_train` `1..350` (`331` windows); empirical $Q_{\text{AE}, 0.01}$ = `51.6027` calibrated on out-of-sample `d00` `351..500` (`150` windows; val FAR = `0.00%`)

## 1. Normal-Only Detector Benchmark (`c = 3` Persistence)

| Model | Normal FAR (%) | Normal Events/100h | Seen Recall (%) | Seen Mean Delay (min) | Unseen (`1,8,13`) Recall (%) | Hard (`3,9,15`) Mean Recall (%) |
|---|---:|---:|---:|---:|---:|---:|
| M2 PCA ($T^2 \lor Q$) | 2.04% | 22.22 | 64.85% | 55.7 | 97.58% | 5.33% |
| M3 Isolation Forest | 1.81% | 7.41 | 37.02% | 213.8 | 87.04% | 7.08% |
| **M4 Temporal AE (`W=20`)** | **9.05%** | **20.83** | **78.33%** | **55.7** | **97.25%** | **22.38%** |

## 2. Variable-Attribution Fault Localization (Statistical Associations Only)

> [!IMPORTANT]
> **Causal Honesty Statement:** Residual error shares (`PCA Q`, `Temporal AE`) and `SHAP TreeExplainer` attributions measure **statistical associations** between sensor trajectories and anomaly/classifier outputs. Due to closed-loop PID feedback and gas recycle loops in TEP, downstream variables frequently exhibit strong statistical attribution even when the physical disturbance originated upstream; these rankings are **not** proven causal root causes.

### IDV 1 *(Unseen Holdout — SHAP reflects closest seen class)*
- **Top Temporal AE Reconstruction Error:** `xmeas_1` (A Feed (stream 1): 24.8%), `xmv_3` (A Feed Flow Valve (stream 1): 24.6%), `xmv_9` (Stripper Steam Valve: 5.4%)
- **Top PCA $Q$ Residual:** `xmeas_29` (12.3%), `xmeas_21` (10.1%), `xmeas_31` (9.6%)
- **Top XGBoost |SHAP|:** `xmv_9` (Stripper Steam Valve: 26.7%), `xmeas_18` (Stripper Temperature: 6.9%), `xmeas_19` (Stripper Steam Flow: 6.9%)

### IDV 4
- **Top Temporal AE Reconstruction Error:** `xmv_10` (Reactor Cooling Water Flow: 50.5%), `xmeas_3` (E Feed (stream 3): 1.4%), `xmeas_9` (Reactor Temperature: 1.3%)
- **Top PCA $Q$ Residual:** `xmv_10` (37.6%), `xmeas_9` (36.5%), `xmeas_33` (1.5%)
- **Top XGBoost |SHAP|:** `xmv_10` (Reactor Cooling Water Flow: 85.4%), `xmeas_21` (Reactor Cooling Water Outlet Temperature: 2.2%), `xmv_3` (A Feed Flow Valve (stream 1): 1.5%)

### IDV 8 *(Unseen Holdout — SHAP reflects closest seen class)*
- **Top Temporal AE Reconstruction Error:** `xmeas_16` (Stripper Pressure: 14.8%), `xmeas_7` (Reactor Pressure: 12.7%), `xmeas_13` (Product Separator Pressure: 11.6%)
- **Top PCA $Q$ Residual:** `xmeas_16` (14.8%), `xmeas_20` (10.3%), `xmeas_7` (5.3%)
- **Top XGBoost |SHAP|:** `xmeas_10` (Purge Rate (stream 9): 13.7%), `xmeas_22` (Separator Cooling Water Outlet Temperature: 8.2%), `xmeas_16` (Stripper Pressure: 8.0%)

### IDV 13 *(Unseen Holdout — SHAP reflects closest seen class)*
- **Top Temporal AE Reconstruction Error:** `xmeas_7` (Reactor Pressure: 15.1%), `xmeas_16` (Stripper Pressure: 14.3%), `xmeas_13` (Product Separator Pressure: 14.2%)
- **Top PCA $Q$ Residual:** `xmeas_16` (14.6%), `xmeas_38` (9.3%), `xmeas_20` (7.9%)
- **Top XGBoost |SHAP|:** `xmeas_16` (Stripper Pressure: 12.1%), `xmeas_22` (Separator Cooling Water Outlet Temperature: 10.8%), `xmv_11` (Condenser Cooling Water Flow: 9.6%)

### IDV 15
- **Top Temporal AE Reconstruction Error:** `xmeas_31` (Component C in Purge (stream 9): 2.8%), `xmeas_3` (E Feed (stream 3): 2.6%), `xmeas_34` (Component F in Purge (stream 9): 2.5%)
- **Top PCA $Q$ Residual:** `xmeas_33` (6.2%), `xmeas_38` (5.1%), `xmeas_2` (4.4%)
- **Top XGBoost |SHAP|:** `xmv_9` (Stripper Steam Valve: 8.4%), `xmeas_19` (Stripper Steam Flow: 7.0%), `xmeas_18` (Stripper Temperature: 6.6%)

## 3. Diagnostic Figures

- [m4_temporal_ae_vs_pca_comparison.png](figures/m4_temporal_ae_vs_pca_comparison.png)
- [m4_fault_localization_heatmap.png](figures/m4_fault_localization_heatmap.png)
