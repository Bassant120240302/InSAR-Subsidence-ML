import glob
import json
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")  # Save plots cleanly without blocking terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import SplineTransformer
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

PLOT_DIR = "reports/figures"
os.makedirs(PLOT_DIR, exist_ok=True)


def extract_cluster_key(filepath):
    match = re.search(r"(cluster\d+)", os.path.basename(filepath))
    return match.group(1) if match else os.path.basename(filepath)


def build_harmonic_basis(t_arr, knots=()):
    cols = [
        t_arr,
        np.sin(2 * np.pi * t_arr),
        np.cos(2 * np.pi * t_arr),
        np.sin(4 * np.pi * t_arr),
        np.cos(4 * np.pi * t_arr),
    ]
    for k in knots:
        cols.append(np.maximum(0.0, t_arr - k))
    return np.column_stack(cols)


def find_optimal_knot(t_sub, y_sub):
    candidate_knots = np.quantile(t_sub, np.linspace(0.15, 0.85, 18))
    best_knot, best_rss = float(np.median(t_sub)), np.inf
    for k in candidate_knots:
        X_k = build_harmonic_basis(t_sub, knots=(k,))
        m = Ridge(alpha=1.0).fit(X_k, y_sub)
        rss = float(np.sum((y_sub - m.predict(X_k)) ** 2))
        if rss < best_rss:
            best_rss = rss
            best_knot = float(k)
    return round(best_knot, 2)


def main():
    # 1. Load anomaly rankings & auto-discover all cluster time series
    ranked_path = "data/processed/all_clusters_final_ranked_buildings.csv" if os.path.exists("data/processed/all_clusters_final_ranked_buildings.csv") else "all_clusters_final_ranked_buildings.csv"
    if not os.path.exists(ranked_path):
        raise FileNotFoundError(f"'{ranked_path}' not found. Run multi_cluster_anomely.py first.")

    ranked_df = pd.read_csv(ranked_path)
    ts_files = sorted((glob.glob("data/raw/building_timeseries_*.csv") or glob.glob("building_timeseries_*.csv")))
    if not ts_files:
        raise FileNotFoundError("No building_timeseries_*.csv files found in current directory.")

    ts_list = []
    for fpath in ts_files:
        cid = extract_cluster_key(fpath)
        t_tmp = pd.read_csv(fpath)
        t_tmp["cluster_id"] = cid
        ts_list.append(t_tmp)

    ts_df = pd.concat(ts_list, ignore_index=True)
    ts_df["unique_ps_id"] = ts_df["cluster_id"] + "_" + ts_df["ps_ids"]

    raw_date_cols = [c for c in ts_df.columns if c.startswith("d_")]
    date_cols = sorted([c for c in raw_date_cols if not ts_df[c].isna().any()])
    dates = pd.to_datetime([c.replace("d_", "") for c in date_cols], format="%Y%m%d")
    t_years = (dates - dates[0]).days.values / 365.25

    ps_ts = ts_df.groupby(["unique_ps_id", "cluster_id", "ps_ids"], as_index=False)[date_cols].first()
    print(f"Loaded {len(ts_files)} clusters | {len(ps_ts)} unique radar curves | {len(date_cols)} clean dates")

    # 2. Temporal Backtest & 5-Model Selection
    spline_tf = SplineTransformer(n_knots=4, degree=2, knots="uniform", extrapolation="linear", include_bias=False)
    split_idx = int(len(date_cols) * 0.86)
    t_train, t_test = t_years[:split_idx], t_years[split_idx:]
    n_test = len(t_test)

    selection_rows = []
    for _, row in ps_ts.iterrows():
        uid = row["unique_ps_id"]
        y = row[date_cols].values.astype(float)
        y_train, y_test = y[:split_idx], y[split_idx:]

        auto_knot = find_optimal_knot(t_train, y_train)
        candidates = {}

        m_lin = Ridge(alpha=1.0).fit(build_harmonic_basis(t_train, ()), y_train)
        candidates["1_Linear_Harmonic"] = (
            m_lin.predict(build_harmonic_basis(t_test, ())),
            np.std(y_train - m_lin.predict(build_harmonic_basis(t_train, ()))),
        )

        m_pw = Ridge(alpha=1.0).fit(build_harmonic_basis(t_train, (auto_knot,)), y_train)
        candidates["2_AutoKnot_Piecewise"] = (
            m_pw.predict(build_harmonic_basis(t_test, (auto_knot,))),
            np.std(y_train - m_pw.predict(build_harmonic_basis(t_train, (auto_knot,)))),
        )

        sp_tr = np.hstack([spline_tf.fit_transform(t_train.reshape(-1, 1)), build_harmonic_basis(t_train, ())[:, 1:]])
        sp_te = np.hstack([spline_tf.transform(t_test.reshape(-1, 1)), build_harmonic_basis(t_test, ())[:, 1:]])
        m_sp = Ridge(alpha=2.0).fit(sp_tr, y_train)
        candidates["3_Smooth_BSpline"] = (m_sp.predict(sp_te), np.std(y_train - m_sp.predict(sp_tr)))

        try:
            ets = ExponentialSmoothing(y_train, trend="add", damped_trend=True, seasonal=None).fit(optimized=True)
            candidates["4_Holt_Damped_ETS"] = (np.asarray(ets.forecast(n_test)), np.std(y_train - ets.fittedvalues))
        except Exception:
            pass

        try:
            ari = ARIMA(y_train, order=(1, 1, 1)).fit()
            candidates["5_ARIMA_Momentum"] = (
                np.asarray(ari.forecast(steps=n_test)),
                np.std(y_train[1:] - ari.fittedvalues[1:]),
            )
        except Exception:
            pass

        best_name, best_rmse, best_mae, best_pred, best_sigma = None, np.inf, np.inf, None, 0.0
        for name, (pred, sig) in candidates.items():
            rmse = root_mean_squared_error(y_test, pred)
            if rmse < best_rmse:
                best_rmse = rmse
                best_mae = mean_absolute_error(y_test, pred)
                best_name = name
                best_pred = pred
                best_sigma = sig

        lower_95 = best_pred - 1.96 * best_sigma
        breached_95 = bool((y_test[-3:] < lower_95[-3:]).any())

        selection_rows.append({
            "unique_ps_id": uid,
            "cluster_id": row["cluster_id"],
            "selected_model": best_name,
            "detected_knot_yr": auto_knot,
            "backtest_mae_mm": round(best_mae, 2),
            "backtest_rmse_mm": round(best_rmse, 2),
            "latest_holdout_residual_mm": round(float(y_test[-1] - best_pred[-1]), 2),
            "recent_breach_95ci": breached_95,
        })

    bt_df = pd.DataFrame(selection_rows)
    print("\n--- AUTOMATIC MODEL SELECTION WINNERS ---")
    print(bt_df["selected_model"].value_counts().to_string())
    print(f"Median Backtest RMSE across all {len(bt_df)} zones: {bt_df['backtest_rmse_mm'].median():.2f} mm")

    # 3. Full-History Fit & 12-Month Forecast
    future_dates = pd.date_range(start=dates[-1] + pd.Timedelta(days=12), periods=30, freq="12D")
    t_future = (future_dates - dates[0]).days.values / 365.25
    n_fut = len(future_dates)

    forecast_rows = []
    plot_cache = {}

    for _, row in ps_ts.iterrows():
        uid = row["unique_ps_id"]
        y = row[date_cols].values.astype(float)
        m_name = bt_df[bt_df["unique_ps_id"] == uid].iloc[0]["selected_model"]

        if m_name == "4_Holt_Damped_ETS":
            ets_full = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=None).fit(optimized=True)
            y_fit = np.asarray(ets_full.fittedvalues)
            y_fut = np.asarray(ets_full.forecast(n_fut))
        elif m_name == "5_ARIMA_Momentum":
            ari_full = ARIMA(y, order=(1, 1, 1)).fit()
            y_fit = np.asarray(ari_full.fittedvalues)
            y_fut = np.asarray(ari_full.forecast(steps=n_fut))
        elif m_name == "3_Smooth_BSpline":
            sp_all = np.hstack([spline_tf.fit_transform(t_years.reshape(-1, 1)), build_harmonic_basis(t_years, ())[:, 1:]])
            sp_fut = np.hstack([spline_tf.transform(t_future.reshape(-1, 1)), build_harmonic_basis(t_future, ())[:, 1:]])
            reg_sp = Ridge(alpha=2.0).fit(sp_all, y)
            y_fit = reg_sp.predict(sp_all)
            y_fut = reg_sp.predict(sp_fut)
        else:
            knots_full = (find_optimal_knot(t_years, y),) if m_name == "2_AutoKnot_Piecewise" else ()
            X_full = build_harmonic_basis(t_years, knots=knots_full)
            X_fut = build_harmonic_basis(t_future, knots=knots_full)
            reg = Ridge(alpha=1.0).fit(X_full, y)
            y_fit = reg.predict(X_full)
            y_fut = reg.predict(X_fut)

        sigma = np.std(y - y_fit)
        y_fut_lower = y_fut - 1.96 * sigma
        y_fut_upper = y_fut + 1.96 * sigma

        forecast_rows.append({
            "unique_ps_id": uid,
            "forecast_6m_delta_mm": round(float(y_fut[14] - y[-1]), 2),
            "forecast_12m_delta_mm": round(float(y_fut[-1] - y[-1]), 2),
            "projected_12m_net_mm": round(float(y_fut[-1] - y[0]), 2),
            "forecast_95ci_lower_mm": round(float(y_fut_lower[-1] - y[0]), 2),
        })

        plot_cache[uid] = {"y_hist": y, "y_fit": y_fit, "y_fut": y_fut, "lower": y_fut_lower, "upper": y_fut_upper}

    forecast_summary = bt_df.merge(pd.DataFrame(forecast_rows), on="unique_ps_id")

    master_df = ranked_df.merge(
        forecast_summary[[
            "unique_ps_id", "selected_model", "detected_knot_yr", "backtest_rmse_mm",
            "forecast_6m_delta_mm", "forecast_12m_delta_mm", "projected_12m_net_mm",
            "latest_holdout_residual_mm", "recent_breach_95ci",
        ]],
        on="unique_ps_id", how="left",
    )

    def classify_2021_status(row):
        is_high_tier = str(row["priority_tier"]).startswith(("P1", "P2"))
        is_active_drop = (
            bool(row["recent_breach_95ci"])
            or (row["forecast_12m_delta_mm"] <= -5.0)
            or (row["trend_vel_mm_yr"] <= -8.0)
        )
        if is_high_tier and is_active_drop:
            return "Active Accelerating Hazard (Urgent Monitoring)"
        elif is_high_tier and not is_active_drop:
            return "Historical Settlement - Stabilized (Inspect Cracks)"
        elif str(row["priority_tier"]).startswith("P3") or (row["forecast_12m_delta_mm"] <= -4.0):
            return "Watchlist (Moderate / Emerging Drift)"
        return "Normal / Stable"

    master_df["forecast_status"] = master_df.apply(classify_2021_status, axis=1)

    print("\n--- 2021 ENGINEERING STATUS BREAKDOWN BY CLUSTER ---")
    print(pd.crosstab(master_df["cluster_id"], master_df["forecast_status"], margins=True).to_string())

    master_df.to_csv("data/processed/all_clusters_master_report.csv", index=False, float_format="%.7f")

    features = []
    for _, row in master_df.iterrows():
        props = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(float(row["centroid_lon"]), 7), round(float(row["centroid_lat"]), 7)],
            },
            "properties": props,
        })

    with open("data/processed/all_clusters_qgis_with_forecast.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "name": "kujukuri_all_clusters_master", "features": features}, f, indent=2)

    # 4. Save 2021 Forecast Plot
    top_ps = (
        master_df[master_df["priority_tier"].str.startswith(("P1", "P2"))]
        .drop_duplicates(subset=["unique_ps_id"])
        .sort_values("final_risk_score", ascending=False)
        .groupby("cluster_id", as_index=False)
        .head(2)
        .sort_values(["cluster_id", "final_risk_score"], ascending=[True, False])
    )

    if len(top_ps) > 0:
        fig, axes = plt.subplots(len(top_ps), 1, figsize=(13, 3.1 * len(top_ps)), sharex=True)
        if len(top_ps) == 1:
            axes = [axes]
        for ax, (_, r) in zip(axes, top_ps.iterrows()):
            uid = r["unique_ps_id"]
            p = plot_cache[uid]
            n_bldgs = (master_df["unique_ps_id"] == uid).sum()

            ax.plot(dates, p["y_hist"], color="#34495e", marker="o", markersize=2.3, linewidth=1.1, label=f"Observed ({dates[0].year}–{dates[-1].year})")
            ax.plot(dates, p["y_fit"], color="#1f77b4", linewidth=2.0, label=f"Best Fit ({r['selected_model']})")
            ax.plot(future_dates, p["y_fut"], color="#d62728", linestyle="--", linewidth=2.2, label="12-Mo Forecast")
            ax.fill_between(future_dates, p["lower"], p["upper"], color="#d62728", alpha=0.18, label="95% Prediction Interval")
            ax.axvline(dates[-1], color="black", linestyle=":", linewidth=1.3)

            ax.set_title(
                f"{uid} ({n_bldgs} bldgs) | Winner: {r['selected_model']} | RMSE: {r['backtest_rmse_mm']} mm | "
                f"12m: {r['forecast_12m_delta_mm']} mm | {r['forecast_status']}",
                fontsize=9.3, fontweight="bold",
            )
            ax.set_ylabel("Disp (mm)")
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="upper right", fontsize=8, ncol=2)

        plt.xlabel("Date (Historical Observation Window & 12-Month Forecast)", fontsize=10.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{PLOT_DIR}/06_multi_cluster_2021_forecasts.png", dpi=180)
        plt.close()

    print("\nForecasting pipeline complete! Saved:")
    print("  - all_clusters_master_report.csv")
    print("  - all_clusters_qgis_with_forecast.geojson")
    print(f"  - ./{PLOT_DIR}/06_multi_cluster_2021_forecasts.png")


if __name__ == "__main__":
    main()
