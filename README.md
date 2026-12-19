![Monthly Sync](https://https://github.comBassant120240302/InSAR-Subsidence-ML/actions/workflows/auto_sync_and_run.yml/badge.svg) ![Pipeline CI](https://https://github.comBassant120240302/InSAR-Subsidence-ML/actions/workflows/ci.yml/badge.svg)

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
* **Temporal Backtesting:** Evaluates 5 candidate forecasting models per radar scatterer on an unseen 8-month holdout window (`May–Dec 2020`), achieving a **`3.33 mm` median RMSE** across all 54 zones:
  1. `1_Linear_Harmonic` (Ridge)
  2. `2_AutoKnot_Piecewise` (Ridge with data-driven inflection knot search)
  3. `3_Smooth_BSpline` (Quadratic B-Spline + Harmonics)
  4. `4_Holt_Damped_ETS` (Damped Trend Exponential Smoothing)
  5. `5_ARIMA_Momentum` (`ARIMA(1,1,1)`)
* **Engineering Classification (`forecast_status`):** Combines anomaly tiers with 12-month projections and 95% confidence bounds to separate **Active Accelerating Hazards (`156`)** from **Historical Settlement - Stabilized (`41`)**, **Watchlist (`76`)**, and **Normal/Stable (`151`)** buildings.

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
