# Zero-Label Telco Router Anomaly Detection & Drift Guard

End-to-end AIOps pipeline for detecting unseen hardware/network failures on newly deployed Telco routers when **only normal telemetry is available at training time (0 fault labels)**, using **LightGBM** and **XGBoost** self-supervised residual models alongside an **Isolation Forest** baseline, **Static Threshold** baseline, and **Supervised Ablation** proof.

## Repository Layout

```text
├── main.py                              # End-to-end CLI pipeline
├── pyproject.toml                       # uv / pytest / ruff configuration
├── src/
│   ├── config.py                        # Shared schema, split config, atomic Parquet I/O
│   ├── generate_normal_data.py          # Module 1: 30-day deterministic normal telemetry
│   ├── generate_anomaly_drift_data.py   # Module 2: Scenarios A-F evaluation generator
│   ├── data_test.py                     # Colocated unit tests for Modules 1 & 2
│   ├── models/
│   │   ├── features.py                  # Maintenance pre-filter & leak-free point-in-time features
│   │   ├── residual_detector.py         # LightGBM & XGBoost residual anomaly detectors
│   │   ├── baselines.py                 # Static threshold, Isolation Forest, Supervised ablation
│   │   └── models_test.py               # Colocated unit tests for Module 3
│   ├── explainability.py                # Module 4: Residual decomposition, SHAP, SQLite HITL store
│   ├── drift_monitor.py                 # Module 5a: Data Drift (PSI/KS) & Concept Drift monitors
│   ├── evaluate.py                      # Module 5b: Metrics table & matplotlib diagnostic plots
│   └── monitoring_test.py               # Colocated unit tests for Modules 4 & 5
├── data/                                # Runtime Parquet & SQLite files (gitignored)
└── artifacts/                           # Runtime plots & CSV report (gitignored)
```

## Quick Start

```bash
uv sync
uv run ruff check .
uv run pytest -q
uv run python main.py
```

### CLI Options

- `--freq-minutes`: Telemetry sampling interval in minutes (default: `5`).
- `--seed`: Deterministic random seed (default: `42`).
- `--artifacts-dir`: Output directory for diagnostic plots and CSV reports (default: `artifacts`).

## Design & Leakage Safeguards

1. **Zero-Label Formulation:** Binary classification cannot be trained with 0 fault labels. Instead, one LightGBM/XGBoost regressor per target metric (`temp_c`, `cpu_pct`, `latency_ms`, `ram_pct`, `packet_loss_pct`) learns expected normal physics from concurrent other metrics and cyclical time.
2. **No Target Self-Leakage:** When predicting `y_i(t)`, `regressor_feature_columns()` excludes `y_i(t)` **and all lags/rolling stats derived from `y_i`**. Otherwise, sustained faults (e.g., 2-hour Fan Failure at 85°C or 12-hour RAM leak) would copy `y_i(t-1)` and silence the residual after one tick.
3. **Strict Chronological Split:** `Days 1–20` train, `Days 21–25` threshold calibration (`99.5th` percentile of hourly-standardized residuals), `Days 26–30` clean holdout test. Zero shuffling.
4. **Maintenance Suppression:** Scheduled Sunday 02:00–02:30 firmware drops (`is_maintenance_window == True`) are excluded from training and suppressed at alert time.

## Verified Benchmark Results (`seed=42`, `freq=5min`)

### Pre-Drift Comparison (Scenarios A–D)

| Model | Precision | Recall | F1 | PR-AUC | False Alerts / Router-Day | Scen A (Known) | Scen B (Fan) | Scen C (RAM Leak) | Scen D False Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Threshold | 0.7869 | 0.1151 | 0.2008 | 0.1409 | 0.72 | 1.00 | 0.00 | 0.00 | 0.0293 |
| Isolation Forest | 0.6761 | 0.1151 | 0.1967 | 0.3751 | 1.28 | 1.00 | 0.00 | 0.00 | 0.0518 |
| Supervised (Scen A only) | 1.0000 | 0.1151 | 0.2065 | 0.5763 | 0.00 | 1.00 | 0.00 | 0.00 | 0.0000 |
| **LightGBM Residual** | **0.7737** | **1.0000** | **0.8724** | **0.9935** | **6.78** | **1.00** | **1.00** | **1.00** | **0.0180** |
| **XGBoost Residual** | **0.7554** | **1.0000** | **0.8607** | **0.9918** | **7.50** | **1.00** | **1.00** | **1.00** | **0.0180** |

### Model Drift & Recovery in Scenario F (Concept Drift Era)

| Model State | Precision | Recall | F1 | False Alerts / Router-Day |
| :--- | ---: | ---: | ---: | ---: |
| LightGBM (Before Retrain) | 0.0057 | 1.00 | 0.0113 | 285.91 |
| LightGBM (After Retrain) | 0.5538 | 1.00 | 0.7129 | 1.32 |

Generated diagnostic plots in `artifacts/`:
- `fan_failure_residual.png` — Scenario B Fan Failure (flat CPU vs. 85°C temperature vs. LightGBM expectation & z-score).
- `model_comparison.png` — Fault recall on Scenarios A–C vs. false-alarm rate on Scenario D.
- `drift_timeline.png` — Daily normalized anomaly score across Pre-Drift, Data Drift (E), and Concept Drift (F) before/after retraining.
