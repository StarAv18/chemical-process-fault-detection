# Presentation Outline (5–10 Minute Technical Talk) — Project 02

**Title:** Physics-Informed Time-Series Learning for Fault Detection and Diagnosis in Chemical Processes  
**Benchmark:** Tennessee Eastman Process (`braatz_tep`, Mode 1, 21 Faults, 44 Runs)

---

### Slide 1 — Motivation & Problem Setup (1 min)
- Chemical plants are closed-loop, tightly coupled systems (`41` `XMEAS` sensors + `11` `XMV` valves).
- Feedback controllers mask early faults in controlled variables while shifting effort to actuators and downstream units.
- **Disclaimer:** All results evaluate simulated benchmark trajectories (Mode 1, `21` faults), not live plant measurements; attributions are statistical associations, not proven causal root causes.

### Slide 2 — Data Audit & Leakage-Free Experimental Protocol (M0–M1, 1.5 min)
- Audited the `132.96 GiB` DTU archive (`Readme.html`) and adopted canonical `braatz_tep` (`26.46 MB`, `31,700` steps × `52` features, `0` NaNs), fixing `d00.dat`'s raw `(52, 500)` transposition.
- Verified fault onset at **sample `161` (`8.0 h`)** in `d01_te..d21_te` (`160` pre-fault normal steps + `800` faulty steps).
- **Zero-Leakage Contract (`all_checks_passed: true`):** Strict whole-run splits, `d00`-only scaler/threshold fitting, causal trailing windows (`W = 20`), and **3 unseen-fault holdouts** (`IDV 1` step, `IDV 8` random, `IDV 13` slow drift).

### Slide 3 — Classical MSPC Baselines vs. Uncalibrated ML Trap (M2–M3, 1.5 min)
- Show [m2_per_fault_detection_delay.png](figures/m2_per_fault_detection_delay.png) & [m3_detection_tradeoff_far_vs_delay.png](figures/m3_detection_tradeoff_far_vs_delay.png).
- **M2 PCA ($T^2 \lor Q$):** `2.04%` normal FAR (`22.22` events/100h), `64.85%` seen recall, `97.58%` unseen recall—but **`5.33%` mean recall** on closed-loop masked faults `IDV 3, 9, 15`.
- **M3 Uncalibrated Supervised XGBoost:** Boosted `IDV 3, 9, 15` to `77%–92%`, **but exploded normal FAR to `68.96%`** (`150` nuisance events in `216` h) due to `1:17.28` class imbalance.
- **M3 Diagnosis (`18` seen classes):** XGBoost reached `Macro-F1 = 0.8057` ([m3_diagnosis_confusion_matrix.png](figures/m3_diagnosis_confusion_matrix.png)).

### Slide 4 — Temporal Autoencoder & Statistical Localization (M4, 1.5 min)
- Show [m4_temporal_ae_vs_pca_comparison.png](figures/m4_temporal_ae_vs_pca_comparison.png) & [m4_fault_localization_heatmap.png](figures/m4_fault_localization_heatmap.png).
- **M4 Temporal AE (`W=20`, `1,040 -> 32 -> 1,040`):** Raised seen recall to **`78.33%`** and quadrupled hard-fault recall (`22.38%` vs `5.33%` PCA), at `9.05%` normal FAR.
- **Localization Contrast:** On `IDV 4`, PCA (`37.6%`), Temporal AE (`50.5%`), and SHAP (`85.4%`) converged on `xmv_10` (PID cooling compensation). On unseen `IDV 1`, Temporal AE flagged `xmeas_1`/`xmv_3` (`49.4%` combined), while closed-set SHAP pointed downstream to `xmv_9` (`26.7%`).

### Slide 5 — Reliability Upgrades & Final Synthesis (M4b–M5b, 2 min)
- Show [m4b_before_after_comparison.png](figures/m4b_before_after_comparison.png), [m5_master_architecture_comparison.png](figures/m5_master_architecture_comparison.png), & [m5b_final_reliability_gains.png](figures/m5b_final_reliability_gains.png).
- **M4b Two-Stage Gate (`437` causal features):** Slashed supervised FAR **65× (`68.96% -> 1.06%`)**, reaching **`2.55%` normal FAR (`14.35` events/100h)** with **`69.20%` seen recall** and **`97.08%` unseen recall**.
- **M5b Calibrated Multi-Paradigm Stack (`EWMA-PCA + IForest + Temporal AE + XGB`):** Met the strict `<= 1.5%` FAR budget at **`1.30%` normal FAR (`5.09` events/100h — `4.4×` fewer bursts than M2 PCA)** with **`18/18` (`100%`) seen runs** and **`96.00%` unseen recall**.
- **M5b Calibrated & Re-Weighted 18-Class Diagnosis (`W=8`, OOF `T=0.7769`):** Raised step **`Macro-F1` to `0.8287` (`+2.16` pp over M4b)**, cut **`ECE` by `41%` (`0.07349 -> 0.04336`)**, lowered `Brier` to `0.22884`, maintained **`88.89%` run-level accuracy (`16/18`)**, and achieved **Open-Set Selective `AUROC = 0.8142`** (`98.20%` selective accuracy while rejecting `66.25%` of unseen `IDV 1, 8, 13` steps at $\tau = 0.70$).
- **Takeaway & Next Steps:** Tight `d00`-calibrated multi-paradigm stacks + temperature-scaled ensembles enable both low nuisance alarm rates and selective open-set rejection; future work extends to DTU `Modes 2–6` (`132.96 GiB`) and causal graph discovery.
