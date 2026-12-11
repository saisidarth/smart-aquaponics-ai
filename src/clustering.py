"""src/clustering.py

Unsupervised Pond Behavioral Clustering using KMeans and StandardScaler.
Clusters ponds based on aggregated multivariate sensor characteristics.

Disclaimer:
Clusters represent similar observed operational pond behavior under ambient/sensor conditions,
NOT definitive biological diagnoses.
"""

from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import discover_csv_files, load_pond_data
from src.preprocessing import clean_pond_dataframe


def aggregate_pond_profiles(data_dir: str = "data") -> pd.DataFrame:
    """
    Load all available pond CSV datasets, clean them, and compute aggregate mean sensor profiles.
    Returns DataFrame where each row corresponds to one pond with summary statistics.
    """
    discovered = discover_csv_files(data_dir)
    if not discovered:
        return pd.DataFrame()

    sensor_params = ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"]
    profiles = []

    for item in discovered:
        try:
            raw_df, _ = load_pond_data(item["path"])
            clean_df, audit = clean_pond_dataframe(raw_df)
            if clean_df.empty:
                continue

            row = {
                "pond_id": item["pond_id"],
                "display_name": item["display_name"],
                "records_count": len(clean_df)
            }

            for p in sensor_params:
                if p in clean_df.columns:
                    s = clean_df[p].dropna()
                    row[f"{p}_mean"] = round(float(s.mean()), 2) if not s.empty else np.nan
                    row[f"{p}_std"] = round(float(s.std()), 2) if len(s) > 1 else np.nan
                else:
                    row[f"{p}_mean"] = np.nan
                    row[f"{p}_std"] = np.nan

            profiles.append(row)
        except Exception:
            continue

    return pd.DataFrame(profiles)


def cluster_ponds(
    profiles_df: pd.DataFrame,
    n_clusters: int = 3,
    random_state: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[KMeans], Optional[StandardScaler]]:
    """
    Perform KMeans clustering on aggregated pond profiles.
    
    Returns:
        (clustered_df, cluster_summary_dict, model, scaler)
    """
    if profiles_df.empty or len(profiles_df) < 2:
        return profiles_df, {
            "status": "warning",
            "message": "Insufficient ponds (< 2) available to perform clustering."
        }, None, None

    mean_cols = [c for c in profiles_df.columns if c.endswith("_mean")]
    # Keep columns that have non-null values for the majority of ponds
    usable_cols = [c for c in mean_cols if profiles_df[c].notna().sum() >= 2]

    if not usable_cols:
        return profiles_df, {
            "status": "warning",
            "message": "No common sensor feature means available across ponds."
        }, None, None

    # Impute remaining missing means with column median so all ponds can be clustered
    X_df = profiles_df[usable_cols].copy()
    X_imputed = X_df.fillna(X_df.median()).values

    # Restrict n_clusters to not exceed number of ponds
    actual_clusters = min(n_clusters, len(profiles_df))
    if actual_clusters < 2:
        actual_clusters = 2 if len(profiles_df) >= 2 else 1

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    kmeans = KMeans(n_clusters=actual_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    df_clustered = profiles_df.copy()
    df_clustered["cluster"] = [f"Cluster {c + 1}" for c in cluster_labels]
    df_clustered["cluster_id"] = cluster_labels

    # Compute 2D PCA for visual representation
    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_scaled)
    df_clustered["pca_1"] = np.round(pca_coords[:, 0], 3)
    df_clustered["pca_2"] = np.round(pca_coords[:, 1], 3)
    explained_var = round(float(pca.explained_variance_ratio_.sum()) * 100, 1)

    # Cluster summaries
    cluster_summaries = {}
    for cid in range(actual_clusters):
        c_mask = df_clustered["cluster_id"] == cid
        sub = df_clustered.loc[c_mask]
        ponds_in_cluster = sub["display_name"].tolist()

        c_means = {}
        for col in usable_cols:
            param_name = col.replace("_mean", "").replace("_", " ").title()
            c_means[param_name] = round(float(sub[col].mean()), 2)

        cluster_summaries[f"Cluster {cid + 1}"] = {
            "pond_count": len(sub),
            "ponds": ponds_in_cluster,
            "characteristics": c_means,
            "interpretation": (
                f"Cluster {cid + 1} represents {len(sub)} pond(s) exhibiting consistent operational dynamics "
                f"(Avg Temp: {c_means.get('Temperature', 'N/A')}°C, Avg DO: {c_means.get('Dissolved Oxygen', 'N/A')} mg/L, Avg pH: {c_means.get('Ph', 'N/A')})."
            )
        }

    summary_info = {
        "status": "success",
        "n_clusters": actual_clusters,
        "n_ponds": len(df_clustered),
        "features_used": [c.replace("_mean", "") for c in usable_cols],
        "explained_variance_pct": explained_var,
        "cluster_details": cluster_summaries,
        "disclaimer": "Clusters identify similar observed pond behavior and physical trends; they are not biological diagnoses."
    }

    return df_clustered, summary_info, kmeans, scaler


def plot_pond_clusters(df_clustered: pd.DataFrame) -> go.Figure:
    """
    Generate an interactive Plotly scatter chart displaying pond clusters in PCA space.
    """
    if "pca_1" not in df_clustered.columns or "cluster" not in df_clustered.columns:
        fig = go.Figure()
        fig.add_annotation(text="Clustering visualization unavailable", showarrow=False)
        return fig

    fig = px.scatter(
        df_clustered,
        x="pca_1",
        y="pca_2",
        color="cluster",
        text="pond_id",
        hover_data=["display_name", "records_count"],
        title="KMeans Aquaponics Pond Behavioral Clusters (PCA Projection)",
        labels={"pca_1": "Principal Component 1", "pca_2": "Principal Component 2", "cluster": "Behavioral Group"},
        template="plotly_white"
    )

    fig.update_traces(
        textposition="top center",
        marker=dict(size=14, line=dict(width=1.5, color="#1e293b"))
    )

    fig.update_layout(
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig
