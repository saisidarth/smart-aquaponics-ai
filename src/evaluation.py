"""src/evaluation.py

Standardized model performance evaluation utilities for classification, regression,
and anomaly detection.
Enforces the academic principle of never fabricating performance metrics.
"""

from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, r2_score, mean_absolute_error, mean_squared_error
)


def evaluate_classifier(
    y_true: Any,
    y_pred: Any,
    labels: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Evaluate classifier performance on ground-truth labels.
    Only call when ground-truth labels are legitimately available.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    if len(y_t) == 0 or len(y_p) == 0:
        return {"status": "error", "message": "Empty label arrays."}

    if labels is None:
        labels = sorted(list(set(y_t) | set(y_p)))

    acc = float(accuracy_score(y_t, y_p))
    prec = float(precision_score(y_t, y_p, average="macro", zero_division=0))
    rec = float(recall_score(y_t, y_p, average="macro", zero_division=0))
    f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    cm = confusion_matrix(y_t, y_p, labels=labels)

    return {
        "status": "success",
        "sample_count": len(y_t),
        "classes": labels,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist()
    }


def evaluate_regressor(
    y_true: Any,
    y_pred: Any
) -> Dict[str, Any]:
    """
    Evaluate regressor performance (R², MAE, RMSE) on ground-truth target values.
    Only call when ground-truth target values are legitimately available.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    # Filter out any non-finite pairs
    valid_mask = np.isfinite(y_t) & np.isfinite(y_p)
    y_t = y_t[valid_mask]
    y_p = y_p[valid_mask]

    if len(y_t) < 2:
        return {
            "status": "error",
            "message": "Insufficient valid ground-truth target points to evaluate regression metrics."
        }

    r2 = float(r2_score(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))

    return {
        "status": "success",
        "sample_count": len(y_t),
        "r2_score": round(r2, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4)
    }


def evaluate_anomaly_detector(
    y_true_binary: Any,
    y_pred_binary: Any
) -> Dict[str, Any]:
    """
    Evaluate anomaly detector against ground-truth binary labels (1=Normal, -1 or 0=Anomaly).
    Only call when legitimate ground-truth anomaly annotations exist.
    """
    y_t = np.asarray(y_true_binary)
    y_p = np.asarray(y_pred_binary)

    if len(y_t) == 0:
        return {"status": "error", "message": "No ground-truth anomaly annotations available."}

    acc = float(accuracy_score(y_t, y_p))
    prec = float(precision_score(y_t, y_p, average="binary", zero_division=0))
    rec = float(recall_score(y_t, y_p, average="binary", zero_division=0))
    f1 = float(f1_score(y_t, y_p, average="binary", zero_division=0))

    return {
        "status": "success",
        "sample_count": len(y_t),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4)
    }
