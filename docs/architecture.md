# System Architecture & Methodology

1. **Stage 1 — Multi-Cluster Anomaly Detection (`src/anomaly_detection.py`)**:
   - Auto-discovers cluster CSV pairs and creates collision-free `unique_ps_id` keys.
   - Removes per-cluster atmospheric weather spikes and seasonal thermal harmonics prior to Downward CUSUM change-point extraction.
   - Trains a sample-weighted Isolation Forest (60%) + LOF (40%) ensemble and assigns `P1`–`P4` engineering tiers.

2. **Stage 2 — Automated Model Selection & Forecasting (`src/ts_forecasting.py`)**:
   - Evaluates 5 candidate models per radar scatterer (`Linear_Harmonic`, `AutoKnot_Piecewise`, `Smooth_BSpline`, `Holt_Damped_ETS`, `ARIMA_Momentum`) on an 8-month holdout backtest.
   - Projects 12-month trajectories with 95% confidence intervals and outputs `status_2021` classifications.
