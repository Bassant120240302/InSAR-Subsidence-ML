# Multi-Cluster InSAR Building Subsidence Anomaly Detection & Forecasting

An automated two-stage machine learning pipeline for detecting structural ground subsidence anomalies and forecasting 12-month displacement trajectories across coastal buildings in Kujukuri, Chiba (`cluster7`, `cluster12`, and `cluster14` — **424 buildings**, **54 unique radar scatterers**).

> **Data Attribution:** Raw Sentinel-1 InSAR time-series extraction, spatial building footprint matching, and feature engineering were generated via the upstream **[geoSentry](https://github.com/MaramZamel123/geoSentry)** preprocessing pipeline. This repository implements the downstream **Unsupervised Anomaly Detection**, **Time-Series Model Selection**, and **Engineering Risk Classification** system.

---

## Pipeline Architecture

### Stage 1: Multi-Cluster Unsupervised Anomaly Detection (`src/anomaly_detection.py`)
* **Automated Multi-Cluster Ingestion:** Dynamically discovers and pairs `building_features_*.csv` and `building_timeseries_*.csv` files, assigns globally unique scatterer IDs (`unique_ps_id`), and filters incomplete acquisition dates.
* **Signal & Feature Engineering:** Prunes redundant metrics via Spearman correlation (`|r| < 0.85`), subtracts per-cluster spatial median curves to remove atmospheric weather spikes, removes annual thermal cycles, and extracts Downward CUSUM change-point alerts.
* **Sample-Weighted Ensemble:** Trains an inverse-group-weighted **Isolation Forest (60%) + Local Outlier Factor (40%)** ensemble (`85.2%` model consensus, `0.903` Spearman rank stability) and assigns inspection tiers (`P1 - Critical` through `P4 - Normal`).

### Stage 2: Automated Time-Series Model Tournament (`src/ts_forecasting.py`)
* **Temporal Backtesting:** Evaluates 5 candidate forecasting models per radar scatterer on an unseen final 14% holdout window (`2025–2026`), achieving a **`4.68 mm` median RMSE** across all 54 zones:
  1. `1_Linear_Harmonic` (Ridge)
  2. `2_AutoKnot_Piecewise` (Ridge with data-driven inflection knot search)
  3. `3_Smooth_BSpline` (Quadratic B-Spline + Harmonics)
  4. `4_Holt_Damped_ETS` (Damped Trend Exponential Smoothing)
  5. `5_ARIMA_Momentum` (`ARIMA(1,1,1)`)
* **Engineering Classification (`forecast_status`):** Combines anomaly tiers with 12-month projections and 95% confidence bounds to separate **Active Accelerating Hazards (`5`)** from **Historical Settlement - Stabilized (`4`)**, **Watchlist (`182`)**, and **Normal/Stable (`233`)** buildings.

---

## Handling the Satellite Data Gap (2021–2025)
* **Cause of the Gap:** Between **December 2021 and mid-2025**, Sentinel-1 acquisitions contain a multi-year outage gap caused by the **Sentinel-1B power anomaly and mission retirement** prior to **Sentinel-1C** resuming regular 12-day observations.
* **How the Pipeline Handles It:**
  1. **Automatic Gap Detection:** `src/ts_forecasting.py` automatically detects any acquisition gap exceeding **180 days** (`day_diffs > 180`) rather than forcing step-based models (`ARIMA` / `ExponentialSmoothing`) across empty years.
  2. **Era-Aware Regime Splitting:** The **2015–2021 (Pre-Gap)** era is preserved for long-term cumulative displacement context (`projected_12m_net_mm`), while all 5 forecasting models train strictly on the continuous **2025–2026 (Sentinel-1C)** active era so predictions reflect current ground behavior on uniform 12-day intervals.
  3. **Transparent Visualization:** Forecast charts shade the Sentinel-1B outage window without drawing artificial connecting lines across unmeasured years.

---

## Key Visual Results

| PCA Feature Space Separation | Multi-Cluster Spatial Risk Maps |
| :---: | :---: |
| ![PCA](reports/figures/03_pca_separation.png) | ![Spatial Maps](reports/figures/04_spatial_risk_maps.png) |

### 12-Month Multi-Cluster Displacement Forecasts (Top Risk Zones)
![2021 Forecasts](reports/figures/06_multi_cluster_2021_forecasts.png)

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline (1-Click Execution)
Execute both Stage 1 (Anomaly Detection) and Stage 2 (Time-Series Forecasting) sequentially:
```bash
python src/run_pipeline.py
```

*(Or run individual stages separately via `python src/anomaly_detection.py` and `python src/ts_forecasting.py`.)*

## Latest Automated Results (424 Buildings)
- **Anomaly Tiers:** 0 P1-Critical, 9 P2-High, 116 P3-Watchlist, 299 P4-Normal
- **Forecast Status:** 0 Active Hazards, 9 Stabilized

## Automated Monthly Updates
This repository runs an automated GitHub Actions pipeline on the **1st of every month at 06:00 UTC** (`auto_sync_and_run.yml`) to fetch the latest InSAR cluster CSVs from `MaramZamel123/geoSentry`, re-run anomaly detection and 12-month forecasting, and update all reports, models, and figures automatically.

## 🌐 Live Interactive Web Application
Explore the building-level subsidence risk rankings, priority maps (`P1`–`P4`), and 12-month displacement forecasts interactively in your browser:

👉 **[Launch the InSAR Building Subsidence Explorer](https://geosentry-app.vercel.app/)**

### What You Can Do in the App
* **Interactive Spatial Risk Map:** Filter all **424 buildings** across `Cluster 7`, `Cluster 12`, and `Cluster 14` by priority tier (`P1 Critical` to `P4 Normal`) and operational status.
* **Building-Level Time-Series & Forecast Viewer:** Inspect historical Sentinel-1 displacement curves (`2015–2026`), detected CUSUM change points, winning forecast models, and 12-month `95%` prediction intervals for any selected structure.
* **Instant Report Export:** Filter and download building-level risk summaries directly for engineering inspection.

