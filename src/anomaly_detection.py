import glob
import json
import math
import os
import re
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so plots save cleanly without blocking terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

PLOT_DIR = "reports/figures"
os.makedirs(PLOT_DIR, exist_ok=True)


def extract_cluster_key(filepath):
    match = re.search(r"(cluster\d+)", os.path.basename(filepath))
    return match.group(1) if match else os.path.basename(filepath)


def main():
    # ==========================================
    # 1. AUTO-DISCOVER & MERGE ALL CLUSTERS
    # ==========================================
    feature_files = sorted((glob.glob("data/raw/building_features_*.csv") or glob.glob("building_features_*.csv")))
    ts_files = sorted((glob.glob("data/raw/building_timeseries_*.csv") or glob.glob("building_timeseries_*.csv")))

    feat_map = {extract_cluster_key(f): f for f in feature_files}
    ts_map = {extract_cluster_key(f): f for f in ts_files}
    common_clusters = sorted(set(feat_map.keys()) & set(ts_map.keys()))

    if not common_clusters:
        raise FileNotFoundError(
            "No matching building_features_*.csv and building_timeseries_*.csv pairs found in the current folder."
        )

    feat_list, ts_list = [], []
    for cid in common_clusters:
        f_tmp = pd.read_csv(feat_map[cid])
        t_tmp = pd.read_csv(ts_map[cid])
        f_tmp["cluster_id"] = cid
        t_tmp["cluster_id"] = cid
        feat_list.append(f_tmp)
        ts_list.append(t_tmp)

    feat_df = pd.concat(feat_list, ignore_index=True)
    ts_df = pd.concat(ts_list, ignore_index=True)

    raw_date_cols = [c for c in ts_df.columns if c.startswith("d_")]
    date_cols = sorted([c for c in raw_date_cols if not ts_df[c].isna().any()])
    dropped_dates = sorted(set(raw_date_cols) - set(date_cols))

    dates = pd.to_datetime([c.replace("d_", "") for c in date_cols], format="%Y%m%d")
    t_years = (dates - dates[0]).days.values / 365.25

    has_multi_ps = (feat_df["ps_count"] > 1).any()
    ts_keep_cols = (
        ["building_id", "cluster_id", "ps_ids"]
        + (["vel_min_mm_yr", "vel_max_mm_yr", "vel_std_mm_yr"] if has_multi_ps else [])
        + date_cols
    )

    df = feat_df.merge(ts_df[ts_keep_cols], on=["building_id", "cluster_id"], how="inner")
    df["unique_ps_id"] = df["cluster_id"] + "_" + df["ps_ids"]

    # Auto-drop any remaining incomplete date columns
    incomplete_dates = [c for c in date_cols if df[c].isna().any()]
    if incomplete_dates:
        df = df.drop(columns=incomplete_dates)
        date_cols = [c for c in date_cols if c not in incomplete_dates]
        dates = pd.to_datetime([c.replace("d_", "") for c in date_cols], format="%Y%m%d")
        t_years = (dates - dates[0]).days.values / 365.25

    print(f"Auto-detected {len(common_clusters)} clusters: {common_clusters}")
    print(f"Clean shared dates: {len(date_cols)} (Dropped incomplete: {dropped_dates + incomplete_dates})")
    print(f"Total merged buildings: {len(df)} | Unique radar points: {df['unique_ps_id'].nunique()}")
    print(f"Observation span: {dates[0].date()} to {dates[-1].date()}")

    # ==========================================
    # 2. DATA QUALITY AUDIT
    # ==========================================
    print("\n--- DATA QUALITY AUDIT ---")
    print(f"Total missing values: {df.isna().sum().sum()}")
    zero_var_cols = [c for c in feat_df.columns if df[c].nunique() <= 1]
    print(f"Zero-variance columns: {zero_var_cols}")

    cluster_audit = df.groupby("cluster_id").agg(
        total_buildings=("building_id", "count"),
        buffer_direct=("join_type", lambda s: (s == "buffer").sum()),
        nearest_fallback=("join_type", lambda s: (s == "nearest_fallback").sum()),
        unique_ps_points=("unique_ps_id", "nunique"),
        avg_buildings_per_ps=("building_id", lambda s: round(len(s) / df.loc[s.index, "unique_ps_id"].nunique(), 1))
    )
    print("\n--- BREAKDOWN BY CLUSTER ---")
    print(cluster_audit.to_string())

    # ==========================================
    # 3. SAVE EDA & CORRELATION PLOTS
    # ==========================================
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.histplot(data=df, x="trend_vel_mm_yr", hue="cluster_id", bins=22, kde=True, element="step", ax=axes[0])
    axes[0].axvline(-5.0, color="red", linestyle="--", linewidth=1.5, label="Subsidence (-5 mm/yr)")
    axes[0].set_title("Linear Trend Velocity by Cluster (mm/yr)", fontweight="bold")
    axes[0].set_xlabel("Trend Velocity (mm/yr)")

    sns.histplot(data=df, x="vel_delta_120d_mm_yr", hue="cluster_id", bins=22, kde=True, element="step", ax=axes[1])
    axes[1].axvline(-5.0, color="red", linestyle="--", linewidth=1.5, label="Acceleration (-5 mm/yr)")
    axes[1].set_title("Recent 120d Velocity Change by Cluster (mm/yr)", fontweight="bold")
    axes[1].set_xlabel("120d Velocity Delta (mm/yr)")

    sns.scatterplot(
        data=df, x="trend_vel_mm_yr", y="neighborhood_z_score",
        hue="cluster_id", style="join_type", s=75, alpha=0.85, ax=axes[2]
    )
    axes[2].axhline(-3.0, color="red", linestyle="--", linewidth=1.5, label="Spatial Outlier (Z = -3)")
    axes[2].axvline(-5.0, color="gray", linestyle=":", linewidth=1.2)
    axes[2].set_title("Trend Velocity vs. Neighborhood Z-Score", fontweight="bold")
    axes[2].set_xlabel("Trend Velocity (mm/yr)")
    axes[2].set_ylabel("Neighborhood Z-Score")
    axes[2].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/01_eda_distributions.png", dpi=180)
    plt.close()

    # Raw LOS trajectories across all unique radar points
    plt.figure(figsize=(14, 5.5))
    for uid, grp in df.groupby("unique_ps_id"):
        y_vals = grp[date_cols].iloc[0].values
        vel = grp["trend_vel_mm_yr"].iloc[0]
        vel_120d = grp["vel_last_120d_mm_yr"].iloc[0]
        if (vel <= -7.5) or (vel_120d <= -10.0):
            plt.plot(dates, y_vals, linewidth=1.8, alpha=0.9, label=f"{uid} ({vel:.2f} mm/yr, n={len(grp)})")
        else:
            plt.plot(dates, y_vals, color="#bdc3c7", linewidth=0.8, alpha=0.3, zorder=1)
    plt.title(f"Raw LOS Displacement Curves Across All {df['unique_ps_id'].nunique()} Unique Radar Points", fontweight="bold")
    plt.ylabel("Cumulative Displacement (mm)")
    plt.xlabel("Date")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8.5, title="Highlighted Severe Zones")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/01b_raw_trajectories.png", dpi=180)
    plt.close()

    # Spearman correlation matrix
    exclude_meta = {"centroid_lat", "centroid_lon", "ps_count", "neighbor_radius_m"}
    candidate_cols = [
        c for c in feat_df.select_dtypes(include=[np.number]).columns
        if c not in exclude_meta and df[c].nunique() > 1
    ]
    corr_matrix = df[candidate_cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    plt.figure(figsize=(15, 11))
    sns.heatmap(
        corr_matrix, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7.5}, linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Spearman Correlation (r)"}
    )
    plt.title("Feature Correlation Matrix — Identifying Redundant Metrics (|r| >= 0.85)", fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/02_correlation_heatmap.png", dpi=180)
    plt.close()

    # ==========================================
    # 4. FEATURE SELECTION & PER-CLUSTER CUSUM
    # ==========================================
    feature_cols = [
        "trend_vel_mm_yr",
        "neighborhood_z_score",
        "vel_last_120d_mm_yr",
        "vel_delta_120d_mm_yr",
        "residual_std_mm",
        "residual_last_90d_rms_mm"
    ]

    agg_dict = {
        "cluster_id": "first",
        "ps_ids": "first",
        "trend_vel_mm_yr": "first",
        "vel_last_120d_mm_yr": "first",
        "vel_delta_120d_mm_yr": "first",
        "neighborhood_z_score": "median",
        "residual_std_mm": "first",
        "residual_last_90d_rms_mm": "first",
        "mean_coherence": "first",
        **{c: "first" for c in date_cols}
    }

    if has_multi_ps:
        df["vel_spread_mm_yr"] = df["vel_max_mm_yr"] - df["vel_min_mm_yr"]
        multi_features = ["vel_min_mm_yr", "vel_spread_mm_yr", "tilt_gradient_mm_yr_per_m"]
        valid_multi_features = [c for c in multi_features if df[c].nunique() > 1]
        feature_cols.extend(valid_multi_features)
        for col in valid_multi_features:
            agg_dict[col] = "min" if col == "vel_min_mm_yr" else "max"

    ps_df = df.groupby("unique_ps_id", as_index=False).agg(agg_dict)
    cluster_medians = ps_df.groupby("cluster_id")[date_cols].transform("median").values.astype(float)
    cusum_store = {}

    def extract_cusum_features(row, base_frac=0.4, k_sig=0.5, h_sig=4.5):
        uid = row["unique_ps_id"]
        raw_y = row[date_cols].values.astype(float)
        rel_y = raw_y - cluster_medians[row.name]

        X_harm = np.column_stack([
            np.ones_like(t_years), t_years,
            np.sin(2 * np.pi * t_years), np.cos(2 * np.pi * t_years)
        ])
        beta, _, _, _ = np.linalg.lstsq(X_harm, rel_y, rcond=None)
        deseason_rel = rel_y - (beta[2] * np.sin(2 * np.pi * t_years) + beta[3] * np.cos(2 * np.pi * t_years))

        diffs = np.diff(deseason_rel)
        n_base = int(len(diffs) * base_frac)
        mu_0, sig_0 = np.mean(diffs[:n_base]), np.std(diffs[:n_base]) + 1e-6

        s_neg = np.zeros(len(diffs))
        k, thresh = k_sig * sig_0, float(h_sig * sig_0)
        for i in range(1, len(diffs)):
            s_neg[i] = max(0.0, s_neg[i - 1] + (mu_0 - diffs[i] - k))

        max_s = float(np.max(s_neg))
        alert = max_s > thresh
        breach_idx = int(np.argmax(s_neg > thresh)) + 1 if alert else None
        cp_date = dates[breach_idx].strftime("%Y-%m-%d") if alert else "None"

        cusum_store[uid] = {"raw": raw_y, "relative": rel_y, "deseason": deseason_rel, "breach_idx": breach_idx}
        return pd.Series([round(max_s / thresh, 3), alert, cp_date, round(float(raw_y[-1] - raw_y[0]), 2)])

    ps_df[["cusum_ratio", "cusum_alert", "changepoint_date", "net_disp_mm"]] = ps_df.apply(
        extract_cusum_features, axis=1
    )
    model_features = feature_cols + ["cusum_ratio"]

    # ==========================================
    # 5. SCALING, ENSEMBLE TRAINING & EVALUATION
    # ==========================================
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(ps_df[model_features])

    iso_forest = IsolationForest(n_estimators=300, contamination=0.25, random_state=42)
    ps_df["iforest_pred"] = iso_forest.fit_predict(X_scaled)
    raw_iso = -iso_forest.decision_function(X_scaled)
    ps_df["iforest_score"] = (raw_iso - raw_iso.min()) / (raw_iso.max() - raw_iso.min() + 1e-9)

    k_neighbors = min(12, max(4, len(ps_df) // 5))
    lof = LocalOutlierFactor(n_neighbors=k_neighbors, contamination=0.25)
    ps_df["lof_pred"] = lof.fit_predict(X_scaled)
    raw_lof = -lof.negative_outlier_factor_
    ps_df["lof_score"] = (raw_lof - raw_lof.min()) / (raw_lof.max() - raw_lof.min() + 1e-9)

    ps_df["ensemble_risk_score"] = (0.6 * ps_df["iforest_score"] + 0.4 * ps_df["lof_score"]).round(3)
    ps_df["model_anomaly"] = (ps_df["iforest_pred"] == -1) | (ps_df["lof_pred"] == -1)

    sil_score = silhouette_score(X_scaled, ps_df["model_anomaly"].astype(int))
    agreement = (ps_df["iforest_pred"] == ps_df["lof_pred"]).mean() * 100
    print(f"\nModel Evaluation (LOF k={k_neighbors}) -> Silhouette Score: {sil_score:.3f} | IForest vs LOF Agreement: {agreement:.1f}%")

    eval_summary = ps_df.groupby("model_anomaly").agg(
        unique_ps_count=("unique_ps_id", "count"),
        mean_trend_vel=("trend_vel_mm_yr", "mean"),
        mean_last_120d_vel=("vel_last_120d_mm_yr", "mean"),
        mean_net_disp_mm=("net_disp_mm", "mean"),
        median_z_score=("neighborhood_z_score", "median"),
        mean_risk_score=("ensemble_risk_score", "mean")
    ).round(2)
    print("\n--- PHYSICAL SEPARATION: NORMAL (False) VS. ANOMALOUS (True) ---")
    print(eval_summary.to_string())

    # ==========================================
    # 6. SAMPLE-WEIGHTED MODEL & PRIORITY TIERS
    # ==========================================
    df_weighted = df.merge(
        ps_df[["unique_ps_id", "cusum_ratio", "iforest_score"]],
        on="unique_ps_id", how="left"
    ).rename(columns={"iforest_score": "score_dedup"})

    ps_counts = df_weighted["unique_ps_id"].map(df_weighted["unique_ps_id"].value_counts())
    sample_weights = 1.0 / ps_counts

    X_all_scaled = RobustScaler().fit_transform(df_weighted[model_features])
    iso_weighted = IsolationForest(n_estimators=300, contamination=0.25, random_state=42)
    iso_weighted.fit(X_all_scaled, sample_weight=sample_weights)

    raw_w = -iso_weighted.decision_function(X_all_scaled)
    df_weighted["score_weighted"] = (raw_w - raw_w.min()) / (raw_w.max() - raw_w.min() + 1e-9)

    sanity_table = df_weighted.groupby(["unique_ps_id", "cluster_id"], as_index=False).agg(
        bldg_count=("building_id", "count"),
        score_dedup=("score_dedup", "first"),
        score_weighted=("score_weighted", "mean")
    )
    rank_agreement = sanity_table["score_dedup"].corr(sanity_table["score_weighted"], method="spearman")
    print(f"\nSanity Check -> Rank Agreement (Spearman r) Dedup vs Weighted: {rank_agreement:.3f}")

    results_df = df_weighted.merge(
        ps_df[["unique_ps_id", "lof_score", "cusum_alert", "changepoint_date", "net_disp_mm"]],
        on="unique_ps_id", how="left"
    )
    results_df["final_risk_score"] = (
        0.6 * results_df["score_weighted"] + 0.4 * results_df["lof_score"]
    ).round(3)

    def assign_priority(row):
        direct_hit = (row["join_type"] == "buffer") and (row["min_dist_m"] <= 20.0)
        subsiding = (row["trend_vel_mm_yr"] <= -5.0) or (row["vel_last_120d_mm_yr"] <= -8.0)
        severe_physical = (row["trend_vel_mm_yr"] <= -9.0) or (row["vel_last_120d_mm_yr"] <= -10.0)
        high_risk_model = (row["final_risk_score"] >= 0.35) or severe_physical

        if high_risk_model and subsiding:
            return "P1 - Critical (Direct Hit)" if direct_hit else "P2 - High (Fallback Zone)"
        elif subsiding or row["cusum_alert"]:
            return "P3 - Watchlist"
        return "P4 - Normal"

    results_df["priority_tier"] = results_df.apply(assign_priority, axis=1)
    print("\n--- PRIORITY BREAKDOWN BY CLUSTER ---")
    print(pd.crosstab(results_df["cluster_id"], results_df["priority_tier"], margins=True).to_string())

    # ==========================================
    # 7. SAVE CLEAN PCA, SPATIAL MAPS & TRAJECTORY PLOTS
    # ==========================================
    p1_p2_uids = set(results_df[results_df["priority_tier"].str.startswith(("P1", "P2"))]["unique_ps_id"])
    ps_df["is_high_risk_ps"] = ps_df["unique_ps_id"].isin(p1_p2_uids)

    # 7A. Clean Pooled PCA Plot
    pca = PCA(n_components=2)
    coords_2d = pca.fit_transform(X_scaled)
    ps_df["pca1"], ps_df["pca2"] = coords_2d[:, 0], coords_2d[:, 1]

    plt.figure(figsize=(12, 7.5))
    cluster_colors = {"cluster12": "#1f77b4", "cluster14": "#ff7f0e", "cluster7": "#2ca02c"}

    for cid in sorted(ps_df["cluster_id"].unique()):
        c_color = cluster_colors.get(cid, "#7f7f7f")
        norm_grp = ps_df[(ps_df["cluster_id"] == cid) & (~ps_df["is_high_risk_ps"])]
        if len(norm_grp) > 0:
            plt.scatter(
                norm_grp["pca1"], norm_grp["pca2"],
                s=110, color=c_color, marker="o", alpha=0.45, edgecolors="black", linewidth=0.7,
                label=f"{cid} — Normal/Watchlist (n={len(norm_grp)})"
            )
        risk_grp = ps_df[(ps_df["cluster_id"] == cid) & (ps_df["is_high_risk_ps"])]
        if len(risk_grp) > 0:
            plt.scatter(
                risk_grp["pca1"], risk_grp["pca2"],
                s=170, color=c_color, marker="X", alpha=0.95, edgecolors="black", linewidth=1.1,
                label=f"{cid} — High-Risk P1/P2 (n={len(risk_grp)})"
            )

    ps_df["pca_dist"] = np.sqrt(ps_df["pca1"] ** 2 + ps_df["pca2"] ** 2)
    top_outer = ps_df[ps_df["is_high_risk_ps"]].sort_values("pca_dist", ascending=False).head(10)
    offsets = [(10, 8), (10, -12), (-95, 8), (-95, -12), (12, 4), (10, -8), (-90, 6), (8, 10), (-90, -10), (10, 0)]
    for idx, (_, r) in enumerate(top_outer.iterrows()):
        dx, dy = offsets[idx % len(offsets)]
        plt.annotate(
            r["unique_ps_id"],
            xy=(r["pca1"], r["pca2"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7)
        )

    plt.axhline(0, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)
    plt.axvline(0, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)
    plt.title(
        f"Pooled PCA Feature Space Separation (Var Explained: {pca.explained_variance_ratio_.sum()*100:.1f}%)\n"
        "Circles = Normal/Watchlist | Bold X = High-Risk P1/P2 Zones (Top 10 Outer Outliers Labeled)",
        fontsize=11.5, fontweight="bold", pad=12
    )
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var) — Acceleration & CUSUM Severity", fontweight="bold")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var) — Localized Z-Score & Chronic Settlement", fontweight="bold")
    plt.legend(loc="upper left", fontsize=8.5, frameon=True)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/03_pca_separation.png", dpi=220)
    plt.close()

    # 7B. Auto-Grid Spatial Risk Maps (All Clusters)
    clusters_sorted = sorted(results_df["cluster_id"].unique())
    n_clusters = len(clusters_sorted)
    ncols = min(3, n_clusters)
    nrows = math.ceil(n_clusters / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 5.8 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    tier_palette = {
        "P1 - Critical (Direct Hit)": "#d62728",
        "P2 - High (Fallback Zone)": "#ff7f0e",
        "P3 - Watchlist": "#f1c40f",
        "P4 - Normal": "#2ecc71"
    }

    for idx, cid in enumerate(clusters_sorted):
        ax = axes_flat[idx]
        c_df = results_df[results_df["cluster_id"] == cid]
        for tier in ["P4 - Normal", "P3 - Watchlist", "P2 - High (Fallback Zone)", "P1 - Critical (Direct Hit)"]:
            grp = c_df[c_df["priority_tier"] == tier]
            if len(grp) > 0:
                ax.scatter(
                    grp["centroid_lon"], grp["centroid_lat"],
                    s=grp["area_m2"] * 0.95,
                    color=tier_palette[tier],
                    edgecolors="black",
                    linewidth=1.4 if "P1" in tier else 0.65,
                    alpha=0.9,
                    zorder=4 if "P1" in tier else 2,
                    label=f"{tier[:2]} ({len(grp)})"
                )
                if "P1" in tier:
                    top_p1 = grp.sort_values(["final_risk_score", "min_dist_m"], ascending=[False, True]).head(5)
                    for _, r in top_p1.iterrows():
                        ax.annotate(
                            f"{r['building_id']} ({r['min_dist_m']:.1f}m)",
                            (r["centroid_lon"], r["centroid_lat"]),
                            xytext=(5, 5), textcoords="offset points",
                            fontsize=8, fontweight="bold", color="#800000",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#d62728", alpha=0.8)
                        )
        ax.set_title(f"{cid.upper()} ({len(c_df)} buildings)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8.5, frameon=True)

    for empty_idx in range(n_clusters, len(axes_flat)):
        axes_flat[empty_idx].set_visible(False)

    plt.suptitle(
        f"Spatial Risk Maps Across All Clusters ({len(results_df)} Buildings | Marker Size = Area m²)",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/04_spatial_risk_maps.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 7C. Top 2 High-Risk Trajectories Per Cluster (Includes cluster7, cluster12, cluster14)
    top_anom_ps = (
        ps_df[ps_df["is_high_risk_ps"]]
        .sort_values("ensemble_risk_score", ascending=False)
        .groupby("cluster_id", as_index=False)
        .head(2)
        .sort_values(["cluster_id", "ensemble_risk_score"], ascending=[True, False])
    )

    if len(top_anom_ps) > 0:
        fig, axes = plt.subplots(len(top_anom_ps), 1, figsize=(13, 2.9 * len(top_anom_ps)), sharex=True)
        if len(top_anom_ps) == 1:
            axes = [axes]
        for ax, (_, r) in zip(axes, top_anom_ps.iterrows()):
            uid = r["unique_ps_id"]
            s = cusum_store[uid]
            n_linked = (results_df["unique_ps_id"] == uid).sum()
            ax.plot(dates, s["raw"], color="gray", alpha=0.45, linewidth=1.1, label="Raw Disp (mm)")
            ax.plot(dates, s["deseason"], color="#1f77b4", linewidth=2.1, label="Weather-Filtered & Deseasonalized (mm)")
            if s["breach_idx"] is not None:
                ax.axvline(
                    dates[s["breach_idx"]], color="#d62728", linestyle="--",
                    linewidth=1.6, label=f"CUSUM Breach ({r['changepoint_date']})"
                )
            ax.set_title(
                f"{uid} ({n_linked} bldgs) | Trend: {r['trend_vel_mm_yr']:.2f} mm/yr | Net: {r['net_disp_mm']} mm | Risk: {r['ensemble_risk_score']}",
                fontweight="bold", fontsize=9.5
            )
            ax.set_ylabel("Disp (mm)")
            ax.legend(loc="upper right", fontsize=8)
        plt.xlabel("Satellite Acquisition Date")
        plt.tight_layout()
        plt.savefig(f"{PLOT_DIR}/05_top_anomaly_trajectories.png", dpi=180)
        plt.close()

    # ==========================================
    # 8. EXPORT FINAL CSV, GEOJSON & MODEL BUNDLE
    # ==========================================
    tier_to_code = {
        "P1 - Critical (Direct Hit)": 1,
        "P2 - High (Fallback Zone)": 2,
        "P3 - Watchlist": 3,
        "P4 - Normal": 4
    }
    results_df["priority_code"] = results_df["priority_tier"].map(tier_to_code)

    export_cols = [
        "building_id", "cluster_id", "ps_ids", "unique_ps_id", "priority_code", "priority_tier",
        "join_type", "min_dist_m", "mean_coherence", "area_m2", "centroid_lat", "centroid_lon",
        "trend_vel_mm_yr", "vel_last_120d_mm_yr", "vel_delta_120d_mm_yr", "net_disp_mm",
        "neighborhood_z_score", "cusum_ratio", "cusum_alert", "changepoint_date",
        "score_weighted", "lof_score", "final_risk_score"
    ]
    final_export = results_df[export_cols].sort_values(
        ["priority_code", "final_risk_score", "min_dist_m"], ascending=[True, False, True]
    )
    final_export.to_csv("data/processed/all_clusters_final_ranked_buildings.csv", index=False, float_format="%.7f")

    features = []
    for _, row in final_export.iterrows():
        props = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(float(row["centroid_lon"]), 7), round(float(row["centroid_lat"]), 7)]
            },
            "properties": props
        })

    with open("data/processed/all_clusters_qgis.geojson", "w") as f:
        json.dump(
            {"type": "FeatureCollection", "name": "kujukuri_all_clusters_anomalies", "features": features},
            f, indent=2
        )

    joblib.dump(
        {
            "scaler": RobustScaler().fit(df_weighted[model_features]),
            "isolation_forest": iso_weighted,
            "model_features": model_features,
            "clusters_trained_on": clusters_sorted,
            "train_score_min": float(raw_w.min()),
            "train_score_max": float(raw_w.max())
        },
        "models/insar_multi_cluster_model.joblib"
    )

    print("\nPipeline complete! Saved:")
    print("  - all_clusters_final_ranked_buildings.csv")
    print("  - all_clusters_qgis.geojson")
    print("  - insar_multi_cluster_model.joblib")
    print(f"  - 6 PNG diagnostic charts inside ./{PLOT_DIR}/")

if __name__ == "__main__":
    main()
