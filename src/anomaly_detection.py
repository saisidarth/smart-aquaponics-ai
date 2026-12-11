"""src/anomaly_detection.py

Unsupervised Machine Learning Anomaly Detection using Isolation Forest and StandardScaler.
Detects sensor drift, sensor dropouts, electrical noise, and abnormal water quality spikes.
"""

from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go


def detect_anomalies(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    contamination: float = 0.05,
    n_estimators: int = 200,
    random_state: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[IsolationForest], Optional[StandardScaler]]:
    """
    Train an Isolation Forest model to detect multivariate anomalies across sensor readings.

    Args:
        df: Input DataFrame containing cleaned sensor data.
        feature_cols: List of numeric sensor features to use. If None, uses standard monitored sensors.
        contamination: Proportion of outliers expected in the data set (default: 0.05).
        n_estimators: Number of base estimators in the ensemble (default: 200).
        random_state: Random state for reproducibility.

    Returns:
        (df_with_anomalies, metrics_dict, model, scaler)
    """
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="first")].copy()

    default_candidates = [
        "temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"
    ]
    if feature_cols is None:
        feature_cols = [c for c in default_candidates if c in df.columns]

    # Ensure features exist and are numeric
    valid_features = [
        c for c in feature_cols
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not valid_features:
        empty_metrics = {
            "total_records": 0,
            "normal_records": 0,
            "anomaly_records": 0,
            "anomaly_percentage": 0.0,
            "status": "error",
            "message": "No valid numeric features found for anomaly detection."
        }
        return df.copy(), empty_metrics, None, None

    # Work with rows that have complete values for the selected features
    valid_mask = df[valid_features].notna().all(axis=1)
    df_valid = df.loc[valid_mask].copy()

    if len(df_valid) < 10:
        empty_metrics = {
            "total_records": len(df_valid),
            "normal_records": len(df_valid),
            "anomaly_records": 0,
            "anomaly_percentage": 0.0,
            "status": "warning",
            "message": "Insufficient records (<10) with complete feature values to train Isolation Forest."
        }
        df_out = df.copy()
        df_out["anomaly"] = "Normal"
        df_out["anomaly_score"] = 0.0
        return df_out, empty_metrics, None, None

    X = np.asarray(df_valid[valid_features].values, dtype=float)

    # 1. Feature scaling with StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Train Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1
    )
    predictions = iso_forest.fit_predict(X_scaled)  # 1 for normal, -1 for anomaly
    # Decision function: lower values mean more anomalous. Invert for intuitive anomaly score
    raw_scores = iso_forest.decision_function(X_scaled)
    # Normalized anomaly score between 0 and 1 (higher = more anomalous)
    min_score, max_score = raw_scores.min(), raw_scores.max()
    if max_score > min_score:
        normalized_scores = 1.0 - (raw_scores - min_score) / (max_score - min_score)
    else:
        normalized_scores = np.zeros_like(raw_scores)

    # 3. Assign results back
    df_valid["anomaly"] = np.where(predictions == -1, "Anomaly", "Normal")
    df_valid["anomaly_score"] = np.round(normalized_scores, 4)

    # Merge results back into original dataframe
    df_result = df.copy()
    df_result["anomaly"] = "Normal"
    df_result["anomaly_score"] = 0.0

    df_result.loc[valid_mask, "anomaly"] = df_valid["anomaly"]
    df_result.loc[valid_mask, "anomaly_score"] = df_valid["anomaly_score"]

    # 4. Metrics
    total = len(df_valid)
    anomalies = int((predictions == -1).sum())
    normal = total - anomalies
    pct = round((anomalies / total) * 100, 2) if total > 0 else 0.0

    metrics = {
        "total_records": total,
        "normal_records": normal,
        "anomaly_records": anomalies,
        "anomaly_percentage": pct,
        "features_used": valid_features,
        "contamination": contamination,
        "n_estimators": n_estimators,
        "status": "success",
        "message": f"Successfully detected {anomalies} anomalies ({pct}%) using Isolation Forest."
    }

    return df_result, metrics, iso_forest, scaler


def create_anomaly_chart(
    df: pd.DataFrame,
    parameter: str = "temperature",
    timestamp_col: Optional[str] = "timestamp"
) -> go.Figure:
    """
    Generate an interactive Plotly visualization distinguishing Normal vs Anomaly data points.
    """
    fig = go.Figure()

    if parameter not in df.columns:
        fig.add_annotation(
            text=f"Parameter '{parameter}' not found in dataset",
            showarrow=False,
            font=dict(size=14, color="#ef4444")
        )
        return fig

    # X-axis: timestamp or index
    use_ts = timestamp_col and timestamp_col in df.columns and df[timestamp_col].notna().any()
    x_data = df[timestamp_col] if use_ts else df.index

    # Normal and anomaly masks
    if "anomaly" in df.columns:
        normal_mask = df["anomaly"] == "Normal"
        anomaly_mask = df["anomaly"] == "Anomaly"
    else:
        normal_mask = pd.Series(True, index=df.index)
        anomaly_mask = pd.Series(False, index=df.index)

    fig.add_trace(go.Scatter(
        x=x_data[normal_mask],
        y=df.loc[normal_mask, parameter],
        mode="markers",
        name="Normal",
        marker=dict(color="#0284c7", size=4, opacity=0.7),
        hovertemplate="Time: %{x}<br>Value: %{y:.2f}<br>Status: Normal<extra></extra>"
    ))

    # Anomaly points
    if anomaly_mask.any():
        fig.add_trace(go.Scatter(
            x=x_data[anomaly_mask],
            y=df.loc[anomaly_mask, parameter],
            mode="markers",
            name="Anomaly",
            marker=dict(color="#ef4444", size=8, symbol="diamond", line=dict(width=1, color="#991b1b")),
            hovertemplate="Time: %{x}<br>Value: %{y:.2f}<br>Status: <b>ANOMALY</b><extra></extra>"
        ))

    x_title = "Timestamp" if use_ts else "Record Index"
    param_title = parameter.replace("_", " ").title()

    fig.update_layout(
        title=f"Isolation Forest Anomaly Detection — {param_title}",
        xaxis_title=x_title,
        yaxis_title=f"{param_title} Value",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40),
        hovermode="closest"
    )

    return fig


def summarize_abnormal_features(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Identify which sensors had the most abnormal or extreme values during detected anomaly events.
    Compares anomaly points against normal reference statistics.
    """
    if "anomaly" not in df.columns or (df["anomaly"] == "Anomaly").sum() == 0:
        return pd.DataFrame()

    if feature_cols is None:
        feature_cols = [
            c for c in ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity", "humidity", "light"]
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
        ]

    normal_df = df[df["anomaly"] == "Normal"]
    anom_df = df[df["anomaly"] == "Anomaly"]

    rows = []
    for col in feature_cols:
        norm_s = normal_df[col].dropna()
        anom_s = anom_df[col].dropna()
        if norm_s.empty or anom_s.empty:
            continue

        norm_mean = float(norm_s.mean())
        norm_std = float(norm_s.std()) if len(norm_s) > 1 else 1.0
        if norm_std == 0:
            norm_std = 1.0

        # Mean absolute z-score deviation in anomalies
        z_scores = np.abs((anom_s - norm_mean) / norm_std)
        mean_dev_z = float(z_scores.mean())
        max_dev_z = float(z_scores.max())

        rows.append({
            "parameter": col,
            "display_name": col.replace("_", " ").title(),
            "normal_mean": round(norm_mean, 2),
            "anomaly_mean": round(float(anom_s.mean()), 2),
            "anomaly_min": round(float(anom_s.min()), 2),
            "anomaly_max": round(float(anom_s.max()), 2),
            "mean_z_score_deviation": round(mean_dev_z, 2),
            "max_z_score_deviation": round(max_dev_z, 2)
        })

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(by="mean_z_score_deviation", ascending=False).reset_index(drop=True)
    return summary_df

