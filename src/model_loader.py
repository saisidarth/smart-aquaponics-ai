"""src/model_loader.py

Centralized persistence and loading hub for all trained machine learning models,
scalers, feature lists, and registry metadata.
Guarantees consistent inference without re-training.
"""

import os
import json
from typing import Dict, List, Optional, Tuple, Any
import joblib


def load_model_registry(models_dir: str = "models") -> Optional[Dict[str, Any]]:
    """Load model registry metadata if available."""
    registry_path = os.path.join(models_dir, "model_registry.json")
    if os.path.exists(registry_path):
        try:
            with open(registry_path, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def check_models_available(models_dir: str = "models") -> Dict[str, Any]:
    """
    Check whether previously trained persistent models and feature lists exist on disk.
    
    Returns:
        {
            "all_available": bool,
            "isolation_forest": bool,
            "classifier": bool,
            "do_regressor": bool,
            "kmeans": bool,
            "registry": Optional[Dict[str, Any]]
        }
    """
    iso_ok = (
        os.path.exists(os.path.join(models_dir, "isolation_forest.joblib")) and
        os.path.exists(os.path.join(models_dir, "isolation_scaler.joblib")) and
        os.path.exists(os.path.join(models_dir, "isolation_features.json"))
    )
    clf_ok = (
        os.path.exists(os.path.join(models_dir, "water_quality_classifier.joblib")) and
        os.path.exists(os.path.join(models_dir, "classifier_features.json"))
    )
    reg_ok = (
        os.path.exists(os.path.join(models_dir, "do_regressor.joblib")) and
        os.path.exists(os.path.join(models_dir, "regressor_features.json"))
    )
    km_ok = (
        os.path.exists(os.path.join(models_dir, "kmeans.joblib")) and
        os.path.exists(os.path.join(models_dir, "kmeans_scaler.joblib")) and
        os.path.exists(os.path.join(models_dir, "kmeans_features.json"))
    )

    all_ok = iso_ok and clf_ok and reg_ok and km_ok
    registry = load_model_registry(models_dir)

    return {
        "all_available": all_ok,
        "isolation_forest": iso_ok,
        "classifier": clf_ok,
        "do_regressor": reg_ok,
        "kmeans": km_ok,
        "registry": registry
    }


def load_isolation_forest(models_dir: str = "models") -> Tuple[Optional[Any], Optional[Any], List[str]]:
    """
    Load saved Isolation Forest, StandardScaler, and training feature list.
    Returns: (model, scaler, feature_list)
    """
    m_path = os.path.join(models_dir, "isolation_forest.joblib")
    s_path = os.path.join(models_dir, "isolation_scaler.joblib")
    f_path = os.path.join(models_dir, "isolation_features.json")

    if not (os.path.exists(m_path) and os.path.exists(s_path) and os.path.exists(f_path)):
        return None, None, []

    model = joblib.load(m_path)
    scaler = joblib.load(s_path)
    with open(f_path, "r") as f:
        features = json.load(f)

    return model, scaler, features


def load_classifier(models_dir: str = "models") -> Tuple[Optional[Any], Optional[Any], List[str]]:
    """
    Load saved RandomForestClassifier, optional scaler, and training feature list.
    Returns: (model, scaler, feature_list)
    """
    m_path = os.path.join(models_dir, "water_quality_classifier.joblib")
    s_path = os.path.join(models_dir, "classifier_scaler.joblib")
    f_path = os.path.join(models_dir, "classifier_features.json")

    if not (os.path.exists(m_path) and os.path.exists(f_path)):
        return None, None, []

    model = joblib.load(m_path)
    scaler = joblib.load(s_path) if os.path.exists(s_path) else None
    with open(f_path, "r") as f:
        features = json.load(f)

    return model, scaler, features


def load_regressor(models_dir: str = "models") -> Tuple[Optional[Any], List[str]]:
    """
    Load saved RandomForestRegressor for Dissolved Oxygen and training feature list.
    Returns: (model, feature_list)
    """
    m_path = os.path.join(models_dir, "do_regressor.joblib")
    f_path = os.path.join(models_dir, "regressor_features.json")

    if not (os.path.exists(m_path) and os.path.exists(f_path)):
        return None, []

    model = joblib.load(m_path)
    with open(f_path, "r") as f:
        features = json.load(f)

    return model, features


def load_kmeans(models_dir: str = "models") -> Tuple[Optional[Any], Optional[Any], List[str]]:
    """
    Load saved KMeans clustering model, StandardScaler, and training feature list.
    Returns: (model, scaler, feature_list)
    """
    m_path = os.path.join(models_dir, "kmeans.joblib")
    s_path = os.path.join(models_dir, "kmeans_scaler.joblib")
    f_path = os.path.join(models_dir, "kmeans_features.json")

    if not (os.path.exists(m_path) and os.path.exists(s_path) and os.path.exists(f_path)):
        return None, None, []

    model = joblib.load(m_path)
    scaler = joblib.load(s_path)
    with open(f_path, "r") as f:
        features = json.load(f)

    return model, scaler, features
