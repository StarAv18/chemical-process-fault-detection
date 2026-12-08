# Project 02: Physics-Informed Time-Series Learning for Fault Detection and Diagnosis in Chemical Processes

A rigorously gated, leakage-free machine learning and process systems engineering project studying fault detection, fault diagnosis, and statistical variable localization on the **Tennessee Eastman Process (TEP)** benchmark (`braatz_tep`, Mode 1, `21` faults across `44` trajectories; cross-referenced against the `132.96 GiB` DTU Extended TEP specification `10.11583/DTU.13385936.v1`).

> [!IMPORTANT]
> **Simulation, Physics & Causal Disclaimer:** All datasets consist of **simulated closed-loop chemical plant trajectories**—not live industrial measurements. Process-aware causal features (`diff1`, rolling windows, EWMA, and thermodynamic differentials $\Delta P, \Delta T$) are kept strictly distinct from equation-constrained PINNs, and variable-attribution maps (`PCA Q`, `Temporal AE`, `SHAP`) represent **statistical associations**, not proven causal root causes.

---

## Headline Results (`c = 3` Persistence, `216.0` Untouched Normal Hours)

| Milestone | Detector | Normal FAR (%) | Events / 100h | Seen Recall (`18`) | Unseen Recall (`IDV 1,8,13`) |
|---|---|---:|---:|---:|---:|
| M2 | PCA Combined ($T^2 \lor Q$, `52` raw) | 2.04% | 22.22 | 64.85% | **97.58%** |
| M3 | Isolation Forest (`208` causal) | 1.81% | 7.41 | 37.02% | 87.04% |
| M3 | XGBoost Binary (uncalibrated, `208`) | 68.96% | 69.44 | 97.12% | 99.54% |
| M4 | Temporal Autoencoder (`W=20`, `1,040`) | 9.05% | 20.83 | 78.33% | 97.25% |
| M4b | Stage 1: EWMA-PCA + IForest (`437`) | 1.44% | 11.11 | 66.17% | 97.08% |
| M4b | Stage 2: Calibrated XGBoost (`437`) | **1.06%** | **4.17** | 32.94% | 63.38% |
| M4b | **Two-Stage Hybrid Gate (`437`)** | **2.55%** | **14.35** | **69.20%** | **97.08%** |

- **18-Class Seen-Fault Diagnosis (`14,400` active test steps):** M4b tuned Ensemble (`XGBoost + ExtraTrees + RandomForest` + `W = 5` causal smoothing) achieved **`Macro-F1 = 0.8071`**, **`Balanced Accuracy = 0.8088`**, `Brier = 0.24930`, `ECE = 0.07349`, and **`88.89%` run-level accuracy (`16/18` runs, `Macro-F1 = 0.8611`)**.

---

## Repository Structure

```text
├── configs/                 # Reproducible YAML configs (M0 through M5)
├── data/                    # DATA_DICTIONARY.md, data/README.md (raw/interim/processed gitignored)
├── reports/                 # Final research_report.md, presentation_outline.md, M0-M4b reports & figures/
├── src/                     # End-to-end Python pipeline modules (m0..m5)
├── tests/                   # Pytest verification suite covering M0 through M5
├── DECISIONS_LOG.md         # Architectural & scientific decision log
├── HANDOFF.md               # Final M5 completion summary
├── PROJECT_STATE.md         # Milestone tracker (M0-M5 Complete)
├── environment.yml          # Conda specification (Windows Python 3.12.10)
└── requirements.txt         # Pinned pip dependencies
```

## Reproducing End-to-End (M0–M5)

```powershell
pip install -r requirements.txt
python -m src.m0_data_audit --config configs/m0_data_audit.yaml
python -m src.m1_build_protocol --config configs/m1_experimental_protocol.yaml
python -m src.m2_classical_baselines --config configs/m2_classical_baselines.yaml
python -m src.m3_ml_detection_diagnosis --config configs/m3_ml_models.yaml
python -m src.m4_temporal_and_localization --config configs/m4_temporal_and_localization.yaml
python -m src.m4b_reliability_upgrade --config configs/m4b_reliability_upgrade.yaml
python -m src.m5_robustness_synthesis --config configs/m5_robustness_synthesis.yaml
pytest -v
```
