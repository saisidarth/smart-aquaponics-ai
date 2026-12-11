"""scripts/export_vercel_data.py

Generates a lightweight, 100% real-data JSON snapshot (`public/data/telemetry_snapshot.json`)
from the aquaponics CSV datasets and persisted ML models for the Vercel static control center.
"""

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.thresholds import THRESHOLDS
from src.analysis import compute_summary_stats, count_threshold_violations
from src.clustering import aggregate_pond_profiles, cluster_ponds
from src.data_loader import discover_csv_files, load_pond_data
from src.feature_engineering import prepare_inference_features
from src.insights import generate_natural_language_insights
from src.model_loader import (
    load_isolation_forest,
    load_model_registry,
    load_regressor,
)
from src.preprocessing import clean_pond_dataframe
from src.system_health import (
    compute_data_quality_report,
    compute_nutrient_health,
    compute_system_health,
    generate_system_alerts,
    generate_what_is_happening_now,
)

CORE_PARAMS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "ammonia",
    "nitrate",
    "turbidity",
]


def _clean_num(val: Any, digits: int = 3) -> Any:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    if isinstance(val, (np.floating, float)):
        return round(float(val), digits)
    if isinstance(val, (np.integer, int)):
        return int(val)
    return val


def _downsample_timeseries(df: pd.DataFrame, max_points: int = 160) -> Dict[str, Any]:
    """Return evenly spaced chronological series for core parameters + anomaly flags."""
    if df.empty:
        return {"labels": [], "series": {}, "anomalies": []}

    work = df.copy()
    ts_col = next((c for c in ["timestamp", "created_at", "datetime"] if c in work.columns), None)
    if ts_col and pd.api.types.is_datetime64_any_dtype(work[ts_col]):
        work = work.sort_values(ts_col)

    n = len(work)
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        sampled = work.iloc[idx]
    else:
        sampled = work

    if ts_col and pd.api.types.is_datetime64_any_dtype(sampled[ts_col]):
        labels = [t.strftime("%Y-%m-%d %H:%M") if pd.notna(t) else f"#{i}" for i, t in enumerate(sampled[ts_col])]
    else:
        labels = [f"Rec {i + 1}" for i in range(len(sampled))]

    series: Dict[str, List[Any]] = {}
    for p in CORE_PARAMS:
        if p in sampled.columns:
            series[p] = [_clean_num(v, 2) for v in sampled[p].tolist()]

    anom_flags = []
    if "anomaly" in sampled.columns:
        anom_flags = [1 if a == "Anomaly" else 0 for a in sampled["anomaly"].tolist()]

    return {
        "labels": labels,
        "series": series,
        "anomalies": anom_flags,
    }


def main() -> None:
    data_dir = os.path.join(PROJECT_ROOT, "data")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    out_path = os.path.join(PROJECT_ROOT, "public", "data", "telemetry_snapshot.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    registry = load_model_registry(models_dir) or {}
    iso_m, iso_s, iso_f = load_isolation_forest(models_dir)
    reg_m, reg_f = load_regressor(models_dir)

    discovered = discover_csv_files(data_dir)
    # Put combined_training_data first if present, then sorted ponds
    ordered_items: List[Dict[str, Any]] = []
    combined_item = next((d for d in discovered if d["filename"] == "combined_training_data.csv"), None)
    if combined_item:
        ordered_items.append({**combined_item, "display_name": "Combined Training Set (v6)"})
    for d in discovered:
        if d["filename"] != "combined_training_data.csv":
            ordered_items.append(d)

    datasets_payload: List[Dict[str, Any]] = []
    do_regression_points: List[Dict[str, float]] = []

    for item in ordered_items:
        raw_df, _ = load_pond_data(item["path"])
        clean_df, audit = clean_pond_dataframe(raw_df)
        if clean_df.columns.duplicated().any():
            clean_df = clean_df.loc[:, ~clean_df.columns.duplicated(keep="first")].copy()

        # Isolation Forest inference
        anom_pct = 0.0
        anom_count = 0
        eval_df = clean_df.copy()
        if iso_m is not None and iso_f:
            X_iso, idx_iso, _ = prepare_inference_features(clean_df, iso_f, scaler=iso_s)
            if X_iso is not None and len(X_iso) > 0:
                preds = iso_m.predict(X_iso)
                anom_count = int((preds == -1).sum())
                anom_pct = round((anom_count / len(preds)) * 100.0, 2)
                eval_df.loc[idx_iso, "anomaly"] = np.where(preds == -1, "Anomaly", "Normal")

        # Generate real DO predictions sample from combined dataset
        if item["filename"] == "combined_training_data.csv" and reg_m is not None and reg_f:
            req_cols = reg_f + ["dissolved_oxygen"]
            if all(c in clean_df.columns for c in req_cols):
                valid_reg = clean_df.dropna(subset=req_cols)
                if len(valid_reg) > 250:
                    valid_reg = valid_reg.sample(n=250, random_state=42)
                X_reg = np.asarray(valid_reg[reg_f].values, dtype=float)
                y_pred = reg_m.predict(X_reg)
                for act, pred in zip(valid_reg["dissolved_oxygen"].values, y_pred):
                    do_regression_points.append({
                        "actual": round(float(act), 2),
                        "predicted": round(float(pred), 2),
                    })

        health = compute_system_health(clean_df, anomaly_pct=anom_pct)
        stats_df = compute_summary_stats(clean_df)
        viol_df = count_threshold_violations(clean_df)
        dq = compute_data_quality_report(clean_df)
        nutrient = compute_nutrient_health(clean_df)
        alerts = generate_system_alerts(clean_df, violations_df=viol_df, anomaly_pct=anom_pct)
        summary_nl = generate_what_is_happening_now(
            clean_df,
            health_dict=health,
            stats_df=stats_df,
            violations_df=viol_df,
            anomaly_pct=anom_pct,
        )
        insights = generate_natural_language_insights(
            stats_df,
            viol_df,
            anomaly_metrics={
                "status": "success",
                "total_records": len(clean_df),
                "anomaly_records": anom_count,
                "anomaly_percentage": anom_pct,
                "features_used": iso_f or CORE_PARAMS,
                "contamination": 0.05,
            },
        )

        # Build compact summary stats & violations
        stats_records = []
        if not stats_df.empty:
            for _, r in stats_df.iterrows():
                stats_records.append({
                    "parameter": r["parameter"],
                    "display_name": r["display_name"],
                    "unit": r["unit"],
                    "count": int(r["count"]),
                    "mean": _clean_num(r["mean"], 2),
                    "std": _clean_num(r["std"], 2),
                    "min": _clean_num(r["min"], 2),
                    "max": _clean_num(r["max"], 2),
                    "cv": _clean_num(r["cv"], 3),
                })

        viol_records = []
        if not viol_df.empty:
            for _, r in viol_df.iterrows():
                viol_records.append({
                    "parameter": r["parameter"],
                    "display_name": r["display_name"],
                    "safe_range": r["safe_range"],
                    "unit": r["unit"],
                    "total_records": int(r["total_records"]),
                    "normal_count": int(r["normal_count"]),
                    "warning_count": int(r["warning_count"]),
                    "critical_count": int(r["critical_count"]),
                    "violation_percentage": _clean_num(r["violation_percentage"], 2),
                })

        ts_col = next((c for c in ["timestamp", "created_at", "datetime"] if c in clean_df.columns), None)
        if ts_col and pd.api.types.is_datetime64_any_dtype(clean_df[ts_col]):
            date_range = f"{clean_df[ts_col].min().strftime('%b %d, %Y')} → {clean_df[ts_col].max().strftime('%b %d, %Y')}"
        else:
            date_range = f"{len(clean_df):,} Sequential Readings"

        datasets_payload.append({
            "id": item["pond_id"],
            "name": item["display_name"],
            "filename": item["filename"],
            "raw_rows": int(len(raw_df)),
            "clean_rows": int(len(clean_df)),
            "date_range": date_range,
            "anomaly_count": anom_count,
            "anomaly_pct": anom_pct,
            "health": {
                "score": int(health["score"]),
                "status": health["status"],
                "tagline": health.get("tagline", ""),
                "breakdown": health["breakdown"],
            },
            "data_quality": {
                "quality_score": _clean_num(dq.get("quality_score"), 1),
                "completeness_pct": round(100.0 - float(dq.get("missing_pct", 0.0)), 2),
                "missing_pct": _clean_num(dq.get("missing_pct"), 2),
                "invalid_values": int(dq.get("invalid_values", 0)),
                "duplicate_rows": int(audit.get("duplicates_removed", 0)),
            },
            "nutrient_health": {
                "score": _clean_num(nutrient.get("nutrient_score"), 1),
                "availability_status": nutrient.get("availability_status", "Unmonitored"),
                "ph_uptake_status": nutrient.get("ph_uptake_status", "Unmonitored"),
                "oxygen_status": nutrient.get("oxygen_status", "Unmonitored"),
                "ammonia_status": nutrient.get("ammonia_status", "Unmonitored"),
                "nitrate_mean": _clean_num(nutrient.get("nitrate_avg"), 2),
                "ammonia_mean": _clean_num(nutrient.get("ammonia_avg"), 2),
                "ratio_str": nutrient.get("ratio_str", "N/A"),
            },
            "summary_narrative": summary_nl,
            "alerts": alerts[:8],
            "insights": insights,
            "stats": stats_records,
            "violations": viol_records,
            "timeseries": _downsample_timeseries(eval_df, max_points=160),
        })

    # Pond clustering
    profiles_df = aggregate_pond_profiles(data_dir)
    clustered_df, cluster_info, _, _ = cluster_ponds(profiles_df, n_clusters=3)
    clusters_payload = []
    if not clustered_df.empty and "pca_1" in clustered_df.columns:
        for _, r in clustered_df.iterrows():
            clusters_payload.append({
                "pond_id": str(r["pond_id"]),
                "display_name": str(r["display_name"]),
                "records_count": int(r["records_count"]),
                "cluster": str(r["cluster"]),
                "pca_1": _clean_num(r["pca_1"], 3),
                "pca_2": _clean_num(r["pca_2"], 3),
                "temperature_mean": _clean_num(r.get("temperature_mean"), 2),
                "ph_mean": _clean_num(r.get("ph_mean"), 2),
                "dissolved_oxygen_mean": _clean_num(r.get("dissolved_oxygen_mean"), 2),
                "ammonia_mean": _clean_num(r.get("ammonia_mean"), 2),
                "nitrate_mean": _clean_num(r.get("nitrate_mean"), 2),
                "turbidity_mean": _clean_num(r.get("turbidity_mean"), 2),
            })

    payload = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "registry": registry,
        "thresholds": THRESHOLDS,
        "datasets": datasets_payload,
        "do_regression_points": do_regression_points,
        "pond_clusters": {
            "explained_variance_pct": cluster_info.get("explained_variance_pct"),
            "ponds": clusters_payload,
            "details": cluster_info.get("cluster_details", {}),
        },
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported {len(datasets_payload)} datasets, {len(clusters_payload)} clustered ponds, "
          f"{len(do_regression_points)} DO regression points -> {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
