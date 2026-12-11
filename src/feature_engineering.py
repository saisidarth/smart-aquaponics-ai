"""src/feature_engineering.py

Feature engineering, feature alignment, and compatibility checking.
Ensures identical feature ordering and transformation between training and inference.
"""

from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np

# Canonical feature lists
DEFAULT_ANOMALY_FEATURES = ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"]
DEFAULT_CLASSIFIER_FEATURES = ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"]
DEFAULT_REGRESSOR_FEATURES = ["temperature", "ph", "turbidity", "ammonia", "nitrate"]  # DO is strictly target
DEFAULT_KMEANS_FEATURES = ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"]


def check_feature_compatibility(
    df: pd.DataFrame,
    required_features: List[str]
) -> Dict[str, Any]:
    """
    Compare required model features against columns in an uploaded or target DataFrame.
    
    Returns:
        {
            "is_compatible": bool,
            "required_features": List[str],
            "available_features": List[str],
            "missing_features": List[str],
            "extra_features": List[str]
        }
    """
    df_cols = set(df.columns)
    req_set = set(required_features)

    missing = sorted(list(req_set - df_cols))
    available = [f for f in required_features if f in df_cols]
    extra = sorted(list(df_cols - req_set))

    # A dataset is compatible if ALL required features are present
    is_compatible = len(missing) == 0

    return {
        "is_compatible": is_compatible,
        "required_features": required_features,
        "available_features": available,
        "missing_features": missing,
        "extra_features": extra
    }


def prepare_inference_features(
    df: pd.DataFrame,
    required_features: List[str],
    scaler: Optional[Any] = None
) -> Tuple[Optional[np.ndarray], pd.Index, Dict[str, Any]]:
    """
    Prepares a feature matrix for inference using the EXACT saved feature order and saved scaler.
    
    Strict rules:
    - Never invents missing features.
    - Uses exact saved feature order.
    - Applies scaler.transform() only (NEVER fit_transform).
    - Ignores extra/unrelated columns safely.
    
    Returns:
        (X_matrix, valid_row_index, status_dict)
    """
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="first")].copy()

    compat = check_feature_compatibility(df, required_features)
    if not compat["is_compatible"]:
        return None, pd.Index([]), {
            "status": "incompatible",
            "message": f"Missing required feature columns: {', '.join(compat['missing_features'])}",
            "compat": compat
        }

    # Filter rows with complete data for the required features
    valid_mask = df[required_features].notna().all(axis=1)
    df_valid = df.loc[valid_mask]

    if df_valid.empty:
        return None, pd.Index([]), {
            "status": "empty",
            "message": "No rows contain complete data across all required features.",
            "compat": compat
        }

    # Extract features in EXACT saved order
    X = np.asarray(df_valid[required_features].values, dtype=float)

    # Apply saved scaler if provided
    if scaler is not None:
        try:
            X = scaler.transform(X)
        except Exception as e:
            return None, pd.Index([]), {
                "status": "error",
                "message": f"Feature transformation with saved scaler failed: {str(e)}",
                "compat": compat
            }

    return X, df_valid.index, {
        "status": "ready",
        "valid_rows": len(df_valid),
        "total_rows": len(df),
        "dropped_rows": len(df) - len(df_valid),
        "compat": compat
    }
