"""src/prediction.py

Machine Learning Dissolved Oxygen Prediction using RandomForestRegressor.
Predicts dissolved oxygen (DO) from interrelated physical/chemical water parameters
(Temperature, pH, Turbidity, Ammonia, Nitrate).
DO is never used as an input feature.
"""

from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import plotly.graph_objects as go


def train_do_regressor(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[Dict[str, Any], Optional[RandomForestRegressor], Optional[pd.DataFrame]]:
    """
    Train a Random Forest Regressor to predict dissolved oxygen.
    
    Returns:
        (metrics_dict, trained_model, test_predictions_df)
    """
    target_col = "dissolved_oxygen"

    # Check if target exists
    if target_col not in df.columns:
        return {
            "status": "unavailable",
            "message": "Prediction unavailable for this dataset because dissolved oxygen column is missing."
        }, None, None

    # Available features (DO is strictly excluded)
    default_candidates = [
        "temperature", "ph", "turbidity", "ammonia", "nitrate"
    ]
    if feature_cols is None:
        feature_cols = [c for c in default_candidates if c in df.columns and c != target_col]
    else:
        feature_cols = [c for c in feature_cols if c in df.columns and c != target_col]

    valid_features = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(df[c])
    ]

    if not valid_features:
        return {
            "status": "unavailable",
            "message": "Prediction unavailable for this dataset because sufficient input feature columns are not available."
        }, None, None

    # Check valid rows with complete data for target and features
    cols_needed = valid_features + [target_col]
    df_valid = df.dropna(subset=cols_needed).copy()

    if len(df_valid) < 50:
        return {
            "status": "unavailable",
            "message": f"Prediction unavailable for this dataset because sufficient valid dissolved oxygen records are not available ({len(df_valid)} < 50)."
        }, None, None

    # Subsample if dataset is very large to maintain instant dashboard responsiveness
    max_samples = 40000
    if len(df_valid) > max_samples:
        df_sample = df_valid.sample(n=max_samples, random_state=random_state)
    else:
        df_sample = df_valid

    X = np.asarray(df_sample[valid_features].values, dtype=float)
    y = np.asarray(df_sample[target_col].values, dtype=float)

    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    regressor = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=random_state,
        n_jobs=-1
    )
    regressor.fit(X_train, y_train)

    y_pred = regressor.predict(X_test)

    # Calculate metrics
    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    feat_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(valid_features, regressor.feature_importances_)
    }
    feat_importances = dict(sorted(feat_importances.items(), key=lambda item: item[1], reverse=True))

    # Keep a small sample of test predictions for visualization (max 300 points)
    eval_n = min(300, len(y_test))
    eval_df = pd.DataFrame({
        "actual": y_test[:eval_n],
        "predicted": y_pred[:eval_n]
    })

    metrics = {
        "status": "success",
        "target": target_col,
        "features_used": valid_features,
        "total_records_used": len(df_sample),
        "test_records_count": len(X_test),
        "r2_score": round(r2, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "feature_importances": feat_importances,
        "message": f"Random Forest Regressor achieved R² = {round(r2, 4)}, MAE = {round(mae, 4)} mg/L, RMSE = {round(rmse, 4)} mg/L."
    }

    return metrics, regressor, eval_df


def plot_actual_vs_predicted(eval_df: pd.DataFrame) -> go.Figure:
    """
    Generate an interactive Plotly scatter plot comparing Actual vs Predicted Dissolved Oxygen.
    """
    fig = go.Figure()

    if eval_df is None or eval_df.empty:
        fig.add_annotation(text="No prediction data available to plot", showarrow=False)
        return fig

    # Scatter points
    fig.add_trace(go.Scatter(
        x=eval_df["actual"],
        y=eval_df["predicted"],
        mode="markers",
        name="Predictions",
        marker=dict(color="#0f766e", size=6, opacity=0.7),
        hovertemplate="Actual: %{x:.2f} mg/L<br>Predicted: %{y:.2f} mg/L<extra></extra>"
    ))

    # Perfect prediction identity line (y = x)
    min_val = min(eval_df["actual"].min(), eval_df["predicted"].min())
    max_val = max(eval_df["actual"].max(), eval_df["predicted"].max())

    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        name="Ideal 1:1 Line",
        line=dict(color="#f97316", dash="dash", width=2)
    ))

    fig.update_layout(
        title="Actual vs Predicted Dissolved Oxygen (mg/L)",
        xaxis_title="Actual DO (mg/L)",
        yaxis_title="Predicted DO (mg/L)",
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig
