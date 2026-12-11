"""src/classification.py

Supervised Machine Learning Water Quality Classification using RandomForestClassifier.

Important Note:
Training labels (Normal, Warning, Critical) are generated via domain threshold rules.
This is explicitly a 'Rule-Derived Supervised Classification' model designed to learn
multivariate boundary patterns across interdependent water parameters.
Do NOT claim these labels are manually collected physical ground truth.
"""

from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import plotly.express as px

from config.thresholds import THRESHOLDS, evaluate_water_quality_status


def derive_composite_status(row: pd.Series, parameters: List[str]) -> str:
    """
    Derive the overall water quality status for a record across all monitored parameters.
    Rule logic:
    - If ANY parameter is CRITICAL -> CRITICAL
    - Else if ANY parameter is WARNING -> WARNING
    - Else -> NORMAL
    """
    statuses = []
    for param in parameters:
        val = row.get(param)
        if pd.notna(val):
            st = evaluate_water_quality_status(param, float(val))
            statuses.append(st)

    if not statuses:
        return "UNKNOWN"
    if "CRITICAL" in statuses:
        return "Critical"
    if "WARNING" in statuses:
        return "Warning"
    return "Normal"


def train_water_quality_classifier(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[Dict[str, Any], Optional[RandomForestClassifier]]:
    """
    Train a Random Forest Classifier to predict the overall Water Quality Monitoring Status.
    
    Returns:
        (metrics_dict, trained_model)
    """
    default_candidates = [
        "temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"
    ]
    if feature_cols is None:
        feature_cols = [c for c in default_candidates if c in df.columns]

    valid_features = [
        c for c in feature_cols
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(valid_features) < 2:
        return {
            "status": "error",
            "message": "At least 2 numeric features required to train water quality classifier."
        }, None

    # Filter complete rows for these features
    df_clean = df.dropna(subset=valid_features).copy()

    if len(df_clean) < 30:
        return {
            "status": "error",
            "message": f"Insufficient valid records ({len(df_clean)} < 30) for training classifier."
        }, None

    # Derive supervised labels from threshold rules
    labels = df_clean.apply(lambda r: derive_composite_status(r, valid_features), axis=1)
    df_clean["water_quality_label"] = labels

    # Remove UNKNOWN labels if any
    valid_labels_mask = df_clean["water_quality_label"].isin(["Normal", "Warning", "Critical"])
    df_clean = df_clean.loc[valid_labels_mask]

    class_counts = df_clean["water_quality_label"].value_counts().to_dict()
    unique_classes = sorted(list(class_counts.keys()))

    if len(unique_classes) < 2:
        return {
            "status": "warning",
            "message": (
                f"Classification unavailable: Dataset contains only 1 class ({unique_classes[0]}: {class_counts.get(unique_classes[0])} records). "
                "Supervised classification requires at least 2 distinct classes to train."
            ),
            "class_distribution": class_counts
        }, None

    # Subsample if dataset is enormous (e.g. 200,000+ rows) to keep response instant
    max_train_samples = 50000
    if len(df_clean) > max_train_samples:
        df_train_sample = df_clean.sample(n=max_train_samples, random_state=random_state)
    else:
        df_train_sample = df_clean

    X = np.asarray(df_train_sample[valid_features].values, dtype=float)
    y = np.array(df_train_sample["water_quality_label"].tolist(), dtype=object)

    # Train / Test split safely
    min_count = min(class_counts.values())
    stratify_target = y if min_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_target
    )

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=random_state,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    # Compute evaluation metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=unique_classes)

    # Feature importance
    feat_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(valid_features, clf.feature_importances_)
    }
    feat_importances = dict(sorted(feat_importances.items(), key=lambda item: item[1], reverse=True))

    metrics = {
        "status": "success",
        "model_type": "RandomForestClassifier",
        "methodology": "Rule-derived supervised classification",
        "features_used": valid_features,
        "sample_size": len(df_train_sample),
        "test_size": len(X_test),
        "classes": unique_classes,
        "class_distribution": class_counts,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "feature_importances": feat_importances
    }

    return metrics, clf


def plot_confusion_matrix(metrics: Dict[str, Any]) -> Any:
    """
    Plot the confusion matrix using Plotly express.
    """
    if metrics.get("status") != "success":
        return None

    z = metrics["confusion_matrix"]
    classes = metrics["classes"]

    fig = px.imshow(
        z,
        text_auto=True,
        x=classes,
        y=classes,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Label", y="True Label (Rule-Derived)", color="Count"),
        title="Confusion Matrix — Water Quality Classification"
    )

    fig.update_layout(
        xaxis_title="Predicted Label",
        yaxis_title="True Label (Rule-Derived)",
        margin=dict(l=60, r=40, t=60, b=40),
        template="plotly_white"
    )

    return fig
