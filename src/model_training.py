"""src/model_training.py

End-to-end model training, evaluation, persistence, and registry management.
Saves models, feature lists, scalers, and performance metrics permanently into models/.
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans

from src.data_loader import discover_csv_files, load_pond_data
from src.preprocessing import clean_pond_dataframe, detect_dataset_duplicates
from src.classification import derive_composite_status
from src.clustering import aggregate_pond_profiles
from src.evaluation import evaluate_classifier, evaluate_regressor
from src.model_loader import load_model_registry


def save_model_metadata(
    registry_data: Dict[str, Any],
    models_dir: str = "models"
) -> str:
    """Save model registry metadata dictionary as formatted JSON."""
    os.makedirs(models_dir, exist_ok=True)
    registry_path = os.path.join(models_dir, "model_registry.json")
    with open(registry_path, "w") as f:
        json.dump(registry_data, f, indent=4)
    return registry_path


def train_isolation_forest(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    contamination: float = 0.05,
    n_estimators: int = 200,
    random_state: int = 42,
    models_dir: str = "models"
) -> Dict[str, Any]:
    """Train, evaluate, and serialize Isolation Forest anomaly detector."""
    if features is None:
        features = ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"]

    valid_feats = [f for f in features if f in df.columns]
    valid_mask = df[valid_feats].notna().all(axis=1)
    df_valid = df.loc[valid_mask]

    X = np.asarray(df_valid[valid_feats].values, dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1
    )
    preds = iso.fit_predict(X_scaled)

    total = len(df_valid)
    anomalies = int((preds == -1).sum())
    normal = total - anomalies
    pct = round((anomalies / total) * 100, 2) if total > 0 else 0.0

    # Save to disk
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(iso, os.path.join(models_dir, "isolation_forest.joblib"))
    joblib.dump(scaler, os.path.join(models_dir, "isolation_scaler.joblib"))
    with open(os.path.join(models_dir, "isolation_features.json"), "w") as f:
        json.dump(valid_feats, f, indent=2)

    return {
        "status": "trained",
        "version": "1.0",
        "features": valid_feats,
        "n_estimators": n_estimators,
        "contamination": contamination,
        "total_records": total,
        "normal_records": normal,
        "anomaly_records": anomalies,
        "anomaly_percentage": pct
    }


def train_classifier(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    models_dir: str = "models"
) -> Dict[str, Any]:
    """Train, evaluate, and serialize Random Forest Classifier."""
    if features is None:
        features = ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"]

    valid_feats = [f for f in features if f in df.columns]
    df_clean = df.dropna(subset=valid_feats).copy()

    # Rule-derived labels
    labels = df_clean.apply(lambda r: derive_composite_status(r, valid_feats), axis=1)
    df_clean["label"] = labels
    df_clean = df_clean[df_clean["label"].isin(["Normal", "Warning", "Critical"])]

    class_counts = df_clean["label"].value_counts().to_dict()
    unique_classes = sorted(list(class_counts.keys()))

    if len(unique_classes) < 2:
        return {
            "status": "warning",
            "message": "Insufficient distinct classes in training subset."
        }

    # Sample for training speed if large
    if len(df_clean) > 50000:
        df_sample = df_clean.sample(n=50000, random_state=random_state)
    else:
        df_sample = df_clean

    X = np.asarray(df_sample[valid_feats].values, dtype=float)
    y = np.array(df_sample["label"].tolist(), dtype=object)

    min_cnt = min(class_counts.values())
    strat = y if min_cnt >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )

    clf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=random_state, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    eval_res = evaluate_classifier(y_test, y_pred, labels=unique_classes)

    feat_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(valid_feats, clf.feature_importances_)
    }

    # Save to disk
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(models_dir, "water_quality_classifier.joblib"))
    with open(os.path.join(models_dir, "classifier_features.json"), "w") as f:
        json.dump(valid_feats, f, indent=2)

    return {
        "status": "trained",
        "version": "1.0",
        "features": valid_feats,
        "classes": unique_classes,
        "sample_size": len(df_sample),
        "test_size": len(X_test),
        "metrics": eval_res,
        "feature_importances": feat_importances
    }


def train_regressor(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    models_dir: str = "models"
) -> Dict[str, Any]:
    """Train, evaluate, and serialize Random Forest Regressor for Dissolved Oxygen."""
    target_col = "dissolved_oxygen"
    if features is None:
        features = ["temperature", "ph", "turbidity", "ammonia", "nitrate"]
    valid_feats = [f for f in features if f in df.columns and f != target_col]

    df_clean = df.dropna(subset=valid_feats + [target_col]).copy()
    if len(df_clean) < 50:
        return {"status": "warning", "message": "Insufficient records for DO regression."}

    if len(df_clean) > 40000:
        df_sample = df_clean.sample(n=40000, random_state=random_state)
    else:
        df_sample = df_clean

    X = np.asarray(df_sample[valid_feats].values, dtype=float)
    y = np.asarray(df_sample[target_col].values, dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    reg = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=random_state, n_jobs=-1)
    reg.fit(X_train, y_train)

    y_pred = reg.predict(X_test)
    eval_res = evaluate_regressor(y_test, y_pred)

    feat_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(valid_feats, reg.feature_importances_)
    }

    # Save to disk
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(reg, os.path.join(models_dir, "do_regressor.joblib"))
    with open(os.path.join(models_dir, "regressor_features.json"), "w") as f:
        json.dump(valid_feats, f, indent=2)

    return {
        "status": "trained",
        "version": "1.0",
        "target": target_col,
        "features": valid_feats,
        "sample_size": len(df_sample),
        "test_size": len(X_test),
        "metrics": eval_res,
        "feature_importances": feat_importances
    }


def train_kmeans(
    data_dir: str = "data",
    n_clusters: int = 3,
    random_state: int = 42,
    models_dir: str = "models"
) -> Dict[str, Any]:
    """Train and serialize KMeans clustering model and StandardScaler on pond aggregated profiles."""
    profiles_df = aggregate_pond_profiles(data_dir)
    if profiles_df.empty or len(profiles_df) < 2:
        return {"status": "warning", "message": "Insufficient pond profiles for clustering."}

    mean_cols = [c for c in profiles_df.columns if c.endswith("_mean")]
    usable_cols = [c for c in mean_cols if profiles_df[c].notna().sum() >= 2]
    feature_names = [c.replace("_mean", "") for c in usable_cols]

    X_df = profiles_df[usable_cols].copy()
    X_imputed = X_df.fillna(X_df.median()).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    actual_clusters = min(n_clusters, len(profiles_df))
    kmeans = KMeans(n_clusters=actual_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # Save to disk
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(kmeans, os.path.join(models_dir, "kmeans.joblib"))
    joblib.dump(scaler, os.path.join(models_dir, "kmeans_scaler.joblib"))
    with open(os.path.join(models_dir, "kmeans_features.json"), "w") as f:
        json.dump(feature_names, f, indent=2)

    return {
        "status": "trained",
        "version": "1.0",
        "n_clusters": actual_clusters,
        "features": feature_names,
        "n_ponds_trained": len(profiles_df),
        "disclaimer": "Cluster represents similarity to patterns observed in the original training data."
    }


def _save_convenience_artifacts(
    models_dir: str,
    iso_feats: List[str],
    clf_feats: List[str],
    reg_feats: List[str],
    km_feats: List[str]
):
    """Save feature_config.json and alternative naming artifacts for compliance."""
    os.makedirs(models_dir, exist_ok=True)
    # 1. feature_config.json
    feat_cfg = {
        "isolation_forest": iso_feats,
        "water_quality_classifier": clf_feats,
        "do_regressor": reg_feats,
        "kmeans": km_feats
    }
    with open(os.path.join(models_dir, "feature_config.json"), "w") as f:
        json.dump(feat_cfg, f, indent=4)

    # 2. scaler.joblib alias (copy of isolation_scaler.joblib)
    iso_sc_path = os.path.join(models_dir, "isolation_scaler.joblib")
    if os.path.exists(iso_sc_path):
        sc = joblib.load(iso_sc_path)
        joblib.dump(sc, os.path.join(models_dir, "scaler.joblib"))

    # 3. Alternative model name copies for strict compliance
    clf_path = os.path.join(models_dir, "water_quality_classifier.joblib")
    if os.path.exists(clf_path):
        clf_obj = joblib.load(clf_path)
        joblib.dump(clf_obj, os.path.join(models_dir, "random_forest_classifier.joblib"))

    reg_path = os.path.join(models_dir, "do_regressor.joblib")
    if os.path.exists(reg_path):
        reg_obj = joblib.load(reg_path)
        joblib.dump(reg_obj, os.path.join(models_dir, "random_forest_regressor.joblib"))


def train_all_models(
    data_dir: str = "data",
    models_dir: str = "models",
    training_files: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Train all four models on historical dataset(s), save them, and update model_registry.json.
    Initializes dataset version to v1.
    """
    discovered = discover_csv_files(data_dir)
    if not discovered:
        raise FileNotFoundError(f"No CSV datasets found in {data_dir}")

    # Use specified training files or default to all discovered files
    file_paths = [item["path"] for item in discovered]
    if training_files:
        file_paths = [p for p in file_paths if os.path.basename(p) in training_files or p in training_files]

    # Combine training data across selected historical files
    dfs = []
    total_raw_rows = 0
    for p in file_paths:
        raw_df, _ = load_pond_data(p)
        clean_df, _ = clean_pond_dataframe(raw_df)
        total_raw_rows += len(raw_df)
        # Take a representative sample from each pond for balanced training
        sample_n = min(15000, len(clean_df))
        dfs.append(clean_df.head(sample_n))

    combined_df = pd.concat(dfs, ignore_index=True)

    # Save initial combined dataset if not present
    combined_csv_path = os.path.join(data_dir, "combined_training_data.csv")
    if not os.path.exists(combined_csv_path):
        combined_df.to_csv(combined_csv_path, index=False)

    # 1. Train Isolation Forest
    iso_res = train_isolation_forest(combined_df, models_dir=models_dir)

    # 2. Train Classifier
    clf_res = train_classifier(combined_df, models_dir=models_dir)

    # 3. Train Regressor
    reg_res = train_regressor(combined_df, models_dir=models_dir)

    # 4. Train KMeans
    km_res = train_kmeans(data_dir=data_dir, models_dir=models_dir)

    # Save convenience copies (scaler.joblib, feature_config.json, etc.)
    _save_convenience_artifacts(
        models_dir=models_dir,
        iso_feats=iso_res.get("features", []),
        clf_feats=clf_res.get("features", []),
        reg_feats=reg_res.get("features", []),
        km_feats=km_res.get("features", [])
    )

    # 5. Create Model Registry with versioning
    registry = {
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_version": "1.0",
        "dataset_version": "v1",
        "version_history": ["v1: Baseline trained on 11 historical IoT pond datasets"],
        "training_datasets": [os.path.basename(p) for p in file_paths],
        "total_historical_records_available": total_raw_rows,
        "sample_records_used_for_training": len(combined_df),
        "models": {
            "isolation_forest": iso_res,
            "classifier": clf_res,
            "do_regressor": reg_res,
            "kmeans": km_res
        }
    }

    save_model_metadata(registry, models_dir=models_dir)

    return registry


def preview_dataset_addition(
    new_df: pd.DataFrame,
    data_dir: str = "data",
    models_dir: str = "models"
) -> Dict[str, Any]:
    """
    Preview the duplicate breakdown (X, Y, Z, Y-Z) before appending and retraining.
    Does NOT mutate any dataset or retrain any model.
    """
    combined_csv_path = os.path.join(data_dir, "combined_training_data.csv")
    if os.path.exists(combined_csv_path):
        existing_df = pd.read_csv(combined_csv_path, low_memory=False)
    else:
        # Fallback to loading historical files
        discovered = discover_csv_files(data_dir)
        dfs = []
        for item in discovered:
            raw, _ = load_pond_data(item["path"])
            clean, _ = clean_pond_dataframe(raw)
            dfs.append(clean.head(15000))
        existing_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    valid_new, dup_audit = detect_dataset_duplicates(existing_df, new_df)

    # Determine current and next dataset version
    cur_registry = load_model_registry(models_dir) or {}
    cur_ver_str = cur_registry.get("dataset_version", "v1")
    try:
        cur_num = int(cur_ver_str.replace("v", ""))
    except Exception:
        cur_num = 1
    next_ver_str = f"v{cur_num + 1}"

    return {
        "existing_rows": dup_audit["existing_rows"],
        "new_rows": dup_audit["new_rows"],
        "duplicate_rows": dup_audit["duplicate_rows"],
        "rows_added": dup_audit["rows_added"],
        "duplicate_timestamps": dup_audit.get("duplicate_timestamps_count", 0),
        "current_dataset_version": cur_ver_str,
        "next_dataset_version": next_ver_str,
        "valid_new_df": valid_new
    }


def append_verified_dataset_and_retrain(
    new_df: pd.DataFrame,
    dataset_name: str,
    data_dir: str = "data",
    models_dir: str = "models"
) -> Dict[str, Any]:
    """
    Workflow B: Append verified new records (strictly preventing duplicates),
    save updated combined training dataset, retrain all 4 models, evaluate,
    and update model_registry with new dataset version (v1 -> v2).
    """
    combined_csv_path = os.path.join(data_dir, "combined_training_data.csv")
    if os.path.exists(combined_csv_path):
        existing_df = pd.read_csv(combined_csv_path, low_memory=False)
    else:
        discovered = discover_csv_files(data_dir)
        dfs = []
        for item in discovered:
            raw, _ = load_pond_data(item["path"])
            clean, _ = clean_pond_dataframe(raw)
            dfs.append(clean.head(15000))
        existing_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    # Detect duplicates
    valid_new_df, dup_audit = detect_dataset_duplicates(existing_df, new_df)

    if valid_new_df.empty:
        return {
            "status": "warning",
            "message": "All rows in the uploaded dataset already exist in training data. No new records added.",
            "audit": dup_audit
        }

    # Append valid new records
    updated_combined_df = pd.concat([existing_df, valid_new_df], ignore_index=True)
    # Save back to combined training data file
    updated_combined_df.to_csv(combined_csv_path, index=False)

    # Determine version bump
    cur_registry = load_model_registry(models_dir) or {}
    cur_ver_str = cur_registry.get("dataset_version", "v1")
    try:
        cur_num = int(cur_ver_str.replace("v", ""))
    except Exception:
        cur_num = 1
    next_num = cur_num + 1
    next_ver_str = f"v{next_num}"
    next_model_ver = f"{next_num}.0"

    history = cur_registry.get("version_history", [])
    history.append(f"{next_ver_str}: {cur_ver_str} + {dataset_name} ({dup_audit['rows_added']} new records added)")

    # Retrain models on updated combined data
    iso_res = train_isolation_forest(updated_combined_df, models_dir=models_dir)
    clf_res = train_classifier(updated_combined_df, models_dir=models_dir)
    reg_res = train_regressor(updated_combined_df, models_dir=models_dir)
    km_res = train_kmeans(data_dir=data_dir, models_dir=models_dir)

    _save_convenience_artifacts(
        models_dir=models_dir,
        iso_feats=iso_res.get("features", []),
        clf_feats=clf_res.get("features", []),
        reg_feats=reg_res.get("features", []),
        km_feats=km_res.get("features", [])
    )

    datasets_list = cur_registry.get("training_datasets", [])
    if dataset_name not in datasets_list:
        datasets_list.append(dataset_name)

    new_registry = {
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_version": next_model_ver,
        "dataset_version": next_ver_str,
        "version_formula": f"{next_ver_str} = {cur_ver_str} + {dataset_name}",
        "version_history": history,
        "training_datasets": datasets_list,
        "total_historical_records_available": len(updated_combined_df),
        "sample_records_used_for_training": len(updated_combined_df),
        "last_addition_audit": {
            "dataset_name": dataset_name,
            "existing_rows": dup_audit["existing_rows"],
            "new_rows": dup_audit["new_rows"],
            "duplicate_rows": dup_audit["duplicate_rows"],
            "rows_added": dup_audit["rows_added"],
            "duplicate_timestamps": dup_audit.get("duplicate_timestamps_count", 0)
        },
        "models": {
            "isolation_forest": iso_res,
            "classifier": clf_res,
            "do_regressor": reg_res,
            "kmeans": km_res
        }
    }

    save_model_metadata(new_registry, models_dir=models_dir)

    return {
        "status": "success",
        "message": f"Successfully added {dup_audit['rows_added']:,} records and retrained models.",
        "previous_dataset_version": cur_ver_str,
        "new_dataset_version": next_ver_str,
        "new_model_version": next_model_ver,
        "audit": dup_audit,
        "registry": new_registry
    }

