"""scripts/export_vercel_data.py

Generates `public/data/telemetry_snapshot.json` with 100% real precomputed telemetry,
per-dataset ML evaluations, anomaly inspector samples, correlation matrices, scatter pairs,
histograms, and pond profiles so the Vercel dashboard achieves full parity with app.py.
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

from config.thresholds import THRESHOLDS, evaluate_water_quality_status, get_threshold_config
from src.analysis import compute_summary_stats, count_threshold_violations, kpi_values
from src.anomaly_detection import summarize_abnormal_features
from src.clustering import aggregate_pond_profiles, cluster_ponds
from src.data_loader import discover_csv_files, load_pond_data
from src.evaluation import evaluate_regressor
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

ALL_PARAMS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "ammonia",
    "nitrate",
    "turbidity",
    "humidity",
    "light",
]

CORE_WATER_PARAMS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "ammonia",
    "nitrate",
    "turbidity",
]


def _clean_num(val: Any, digits: int = 3) -> Any:
    if val is None or (isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val))):
        return None
    if isinstance(val, (np.floating, float)):
        return round(float(val), digits)
    if isinstance(val, (np.integer, int)):
        return int(val)
    return val


def _extract_series_block(df: pd.DataFrame, max_points: int = 180) -> Dict[str, Any]:
    if df.empty:
        return {"labels": [], "iso_ts": [], "series": {}, "anomalies": []}

    work = df
    n = len(work)
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        sampled = work.iloc[idx]
    else:
        sampled = work

    ts_col = next((c for c in ["timestamp", "created_at", "datetime"] if c in sampled.columns), None)
    if ts_col and pd.api.types.is_datetime64_any_dtype(sampled[ts_col]):
        labels = [t.strftime("%Y-%m-%d %H:%M") if pd.notna(t) else f"#{i}" for i, t in enumerate(sampled[ts_col])]
        iso_ts = [t.isoformat() if pd.notna(t) else None for t in sampled[ts_col]]
    else:
        labels = [f"Rec {i + 1}" for i in range(len(sampled))]
        iso_ts = []

    series: Dict[str, List[Any]] = {}
    for p in ALL_PARAMS:
        if p in sampled.columns:
            series[p] = [_clean_num(v, 2) for v in sampled[p].tolist()]

    anom_flags = []
    if "anomaly" in sampled.columns:
        anom_flags = [1 if a == "Anomaly" else 0 for a in sampled["anomaly"].tolist()]

    return {
        "labels": labels,
        "iso_ts": iso_ts,
        "series": series,
        "anomalies": anom_flags,
    }


def _compute_histograms(df: pd.DataFrame) -> Dict[str, Any]:
    hists: Dict[str, Any] = {}
    for c in ALL_PARAMS:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].dropna()
            if len(s) < 2:
                continue
            vals = s.values.astype(float)
            counts, edges = np.histogram(vals, bins=24)
            centers = [round(float((edges[i] + edges[i + 1]) / 2.0), 3) for i in range(len(counts))]
            q = np.percentile(vals, [0, 25, 50, 75, 100])
            hists[c] = {
                "centers": centers,
                "counts": [int(x) for x in counts],
                "box": [round(float(x), 3) for x in q],
            }
    return hists


def _compute_correlation(df: pd.DataFrame) -> Dict[str, Any]:
    cols = [c for c in CORE_WATER_PARAMS if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(cols) < 2:
        return {"labels": [], "matrix": []}
    corr = df[cols].corr().fillna(0.0)
    labels = [THRESHOLDS[c]["display_name"] if c in THRESHOLDS else c.title() for c in cols]
    matrix = [[round(float(v), 2) for v in row] for row in corr.values]
    return {"labels": labels, "matrix": matrix}


def _compute_scatter_sample(df: pd.DataFrame, max_points: int = 220) -> Dict[str, List[Any]]:
    cols = [c for c in ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate"] if c in df.columns]
    if not cols or df.empty:
        return {}
    step = max(1, len(df) // max_points)
    sub = df.iloc[::step].head(max_points)
    return {c: [_clean_num(v, 2) for v in sub[c].tolist()] for c in cols}


def _serialize_preview_rows(df: pd.DataFrame, limit: int = 25) -> Dict[str, Any]:
    if df.empty:
        return {"columns": [], "rows": []}
    sub = df.head(limit).copy()
    cols = list(sub.columns)[:12]
    rows = []
    for _, r in sub.iterrows():
        row_obj: Dict[str, Any] = {}
        for c in cols:
            val = r[c]
            if isinstance(val, pd.Timestamp):
                row_obj[c] = val.strftime("%Y-%m-%d %H:%M") if pd.notna(val) else "—"
            elif pd.isna(val):
                row_obj[c] = None
            elif isinstance(val, (float, np.floating)):
                row_obj[c] = round(float(val), 2)
            elif isinstance(val, (int, np.integer)):
                row_obj[c] = int(val)
            else:
                row_obj[c] = str(val)
        rows.append(row_obj)
    return {"columns": cols, "rows": rows}


def main() -> None:
    data_dir = os.path.join(PROJECT_ROOT, "data")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    out_path = os.path.join(PROJECT_ROOT, "public", "data", "telemetry_snapshot.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    registry = load_model_registry(models_dir) or {}
    iso_m, iso_s, iso_f = load_isolation_forest(models_dir)
    reg_m, reg_f = load_regressor(models_dir)

    discovered = discover_csv_files(data_dir)
    ordered_items: List[Dict[str, Any]] = []
    combined_item = next((d for d in discovered if d["filename"] == "combined_training_data.csv"), None)
    if combined_item:
        ordered_items.append({**combined_item, "display_name": "Combined Training Data (v6)"})
    for d in discovered:
        if d["filename"] != "combined_training_data.csv":
            ordered_items.append(d)

    datasets_payload: List[Dict[str, Any]] = []

    for item in ordered_items:
        raw_df, _ = load_pond_data(item["path"])
        clean_df, audit = clean_pond_dataframe(raw_df)
        if clean_df.columns.duplicated().any():
            clean_df = clean_df.loc[:, ~clean_df.columns.duplicated(keep="first")].copy()

        ts_col = next((c for c in ["timestamp", "created_at", "datetime"] if c in clean_df.columns), None)
        if ts_col and pd.api.types.is_datetime64_any_dtype(clean_df[ts_col]):
            clean_df = clean_df.sort_values(ts_col).reset_index(drop=True)

        # Isolation Forest inference
        anom_pct = 0.0
        anom_count = 0
        total_evaluated = len(clean_df)
        eval_df = clean_df.copy()
        eval_df["anomaly"] = "Normal"
        eval_df["anomaly_score"] = 0.0

        if iso_m is not None and iso_f:
            X_iso, idx_iso, _ = prepare_inference_features(clean_df, iso_f, scaler=iso_s)
            if X_iso is not None and len(X_iso) > 0:
                preds = iso_m.predict(X_iso)
                anom_count = int((preds == -1).sum())
                total_evaluated = len(preds)
                anom_pct = round((anom_count / total_evaluated) * 100.0, 2)
                eval_df.loc[idx_iso, "anomaly"] = np.where(preds == -1, "Anomaly", "Normal")
                raw_dec = iso_m.decision_function(X_iso)
                denom = max(1e-6, float(raw_dec.max() - raw_dec.min()))
                eval_df.loc[idx_iso, "anomaly_score"] = np.round(1.0 - (raw_dec - raw_dec.min()) / denom, 3)

        # Per-dataset DO Regressor evaluation
        do_eval_payload: Dict[str, Any] = {"available": False}
        if reg_m is not None and reg_f:
            X_reg, idx_reg, _ = prepare_inference_features(clean_df, reg_f)
            if X_reg is not None and len(X_reg) > 0:
                do_preds = reg_m.predict(X_reg)
                has_gt = "dissolved_oxygen" in clean_df.columns and clean_df["dissolved_oxygen"].notna().sum() > 5
                if has_gt:
                    y_true = clean_df.loc[idx_reg, "dissolved_oxygen"].values
                    m_reg = evaluate_regressor(y_true, do_preds)
                    sample_n = min(180, len(y_true))
                    s_idx = np.linspace(0, len(y_true) - 1, sample_n, dtype=int)
                    yt_s = y_true[s_idx]
                    yp_s = do_preds[s_idx]

                    preview_df = clean_df.loc[idx_reg].copy()
                    preview_df["predicted_do"] = np.round(do_preds, 2)
                    p_cols = [c for c in [ts_col, "dissolved_oxygen", "predicted_do", "temperature", "ph", "turbidity", "ammonia", "nitrate"] if c and c in preview_df.columns]

                    do_eval_payload = {
                        "available": True,
                        "has_ground_truth": True,
                        "r2_score": m_reg.get("r2_score"),
                        "mae": m_reg.get("mae"),
                        "rmse": m_reg.get("rmse"),
                        "validation_records": int(len(y_true)),
                        "points": [
                            {"actual": round(float(a), 2), "predicted": round(float(p), 2)}
                            for a, p in zip(yt_s, yp_s)
                        ],
                        "preview": _serialize_preview_rows(preview_df[p_cols], limit=15),
                    }
                else:
                    do_eval_payload = {
                        "available": True,
                        "has_ground_truth": False,
                        "mean_predicted": round(float(np.mean(do_preds)), 2),
                        "median_predicted": round(float(np.median(do_preds)), 2),
                    }

        # Health, Stats, Violations, Nutrient, DQ, Alerts, Insights
        health = compute_system_health(clean_df, anomaly_pct=anom_pct)
        stats_df = compute_summary_stats(clean_df)
        viol_df = count_threshold_violations(clean_df)
        kpis_list = kpi_values(clean_df)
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
                "total_records": total_evaluated,
                "anomaly_records": anom_count,
                "anomaly_percentage": anom_pct,
                "features_used": iso_f or CORE_WATER_PARAMS,
                "contamination": 0.05,
            },
        )

        # Enrich KPI items with delta % vs 20 observations prior (matching app.py)
        for k in kpis_list:
            p_key = k["parameter"]
            s_vals = clean_df[p_key].dropna() if p_key in clean_df.columns else pd.Series(dtype=float)
            if len(s_vals) > 20:
                prev_v = float(s_vals.iloc[-20])
                cur_v = float(s_vals.iloc[-1])
                k["delta_pct"] = round(((cur_v - prev_v) / max(0.01, abs(prev_v))) * 100.0, 1)
            else:
                k["delta_pct"] = None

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
                    "latest_value": _clean_num(r["latest_value"], 2),
                    "current_status": r["current_status"],
                    "total_records": int(r["total_records"]),
                    "normal_count": int(r["normal_count"]),
                    "warning_count": int(r["warning_count"]),
                    "critical_count": int(r["critical_count"]),
                    "violation_percentage": _clean_num(r["violation_percentage"], 2),
                })

        # Out-of-range sample inspector (up to 15 rows per parameter)
        oor_by_param: Dict[str, Any] = {}
        for p in ALL_PARAMS:
            if p not in eval_df.columns or p not in THRESHOLDS:
                continue
            cfg = THRESHOLDS[p]
            mask = (eval_df[p] < cfg["min"]) | (eval_df[p] > cfg["max"])
            sub_oor = eval_df.loc[mask]
            total_oor = int(mask.sum())
            rows_oor = []
            for idx_r, r in sub_oor.head(15).iterrows():
                rows_oor.append({
                    "index": int(idx_r),
                    "timestamp": r[ts_col].strftime("%Y-%m-%d %H:%M") if (ts_col and pd.notna(r.get(ts_col))) else f"Row {idx_r}",
                    "value": _clean_num(r[p], 2),
                    "status": evaluate_water_quality_status(p, float(r[p])),
                    "anomaly": str(r.get("anomaly", "Normal")),
                    "anomaly_score": _clean_num(r.get("anomaly_score", 0.0), 3),
                })
            oor_by_param[p] = {"total": total_oor, "samples": rows_oor}

        # Anomaly Inspector samples (up to 25 rows) + global Z-score deviations
        anom_rows = eval_df[eval_df["anomaly"] == "Anomaly"]
        anom_samples = []
        feat_list = [f for f in (iso_f or CORE_WATER_PARAMS) if f in eval_df.columns]
        col_means = {f: float(eval_df[f].mean()) for f in feat_list}
        col_stds = {f: max(1e-6, float(eval_df[f].std())) for f in feat_list}

        for idx_r, r in anom_rows.head(25).iterrows():
            vals_dict = {}
            best_feat, best_z, best_val, best_mean, best_unit = "", -1.0, 0.0, 0.0, ""
            for f in feat_list:
                if pd.notna(r[f]):
                    fv = float(r[f])
                    vals_dict[f] = round(fv, 2)
                    z = abs((fv - col_means[f]) / col_stds[f])
                    if z > best_z:
                        cfg_f = get_threshold_config(f)
                        best_z = z
                        best_feat = cfg_f["display_name"] if cfg_f else f.title()
                        best_val = fv
                        best_mean = col_means[f]
                        best_unit = cfg_f["unit"] if cfg_f else ""
            anom_samples.append({
                "index": int(idx_r),
                "timestamp": r[ts_col].strftime("%Y-%m-%d %H:%M") if (ts_col and pd.notna(r.get(ts_col))) else f"Index {idx_r}",
                "anomaly_score": _clean_num(r.get("anomaly_score"), 3),
                "values": vals_dict,
                "top_driver": best_feat,
                "top_z": round(best_z, 2),
                "top_val": round(best_val, 2),
                "top_mean": round(best_mean, 2),
                "top_unit": best_unit,
            })

        abn_df = summarize_abnormal_features(eval_df, feature_cols=feat_list)
        abnormal_summary = []
        if not abn_df.empty:
            for _, r in abn_df.iterrows():
                abnormal_summary.append({
                    "display_name": r["display_name"],
                    "normal_mean": _clean_num(r["normal_mean"], 2),
                    "anomaly_mean": _clean_num(r["anomaly_mean"], 2),
                    "mean_z": _clean_num(r["mean_z_score_deviation"], 2),
                    "max_z": _clean_num(r["max_z_score_deviation"], 2),
                })

        # Missing values breakdown
        missing_counts = [
            {"feature": str(col), "missing": int(cnt)}
            for col, cnt in clean_df.isna().sum().items()
        ]

        # Windows for Live Monitoring
        if ts_col and pd.api.types.is_datetime64_any_dtype(eval_df[ts_col]):
            max_ts = eval_df[ts_col].max()
            df_7d = eval_df[eval_df[ts_col] >= (max_ts - pd.Timedelta(days=7))]
            df_30d = eval_df[eval_df[ts_col] >= (max_ts - pd.Timedelta(days=30))]
        else:
            df_7d = eval_df.tail(min(len(eval_df), 500))
            df_30d = eval_df.tail(min(len(eval_df), 2500))

        date_range = (
            f"{clean_df[ts_col].min().strftime('%b %d, %Y')} → {clean_df[ts_col].max().strftime('%b %d, %Y')}"
            if (ts_col and pd.api.types.is_datetime64_any_dtype(clean_df[ts_col]))
            else f"{len(clean_df):,} Sequential Readings"
        )

        datasets_payload.append({
            "id": item["pond_id"],
            "name": item["display_name"],
            "filename": item["filename"],
            "raw_rows": int(len(raw_df)),
            "clean_rows": int(len(clean_df)),
            "date_range": date_range,
            "anomaly_count": anom_count,
            "total_evaluated": total_evaluated,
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
                "missing_cells": int(dq.get("missing_cells", 0)),
                "missing_pct": _clean_num(dq.get("missing_pct"), 2),
                "duplicate_rows": int(audit.get("duplicates_removed", 0)),
                "invalid_values": int(dq.get("invalid_values", 0)),
                "total_rows": int(dq.get("total_rows", len(clean_df))),
                "total_cols": int(dq.get("total_cols", len(clean_df.columns))),
                "total_cells": int(dq.get("total_cells", 0)),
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
            "alerts": alerts,
            "insights": insights,
            "kpis": kpis_list,
            "stats": stats_records,
            "violations": viol_records,
            "timeseries": {
                "all": _extract_series_block(eval_df, max_points=160),
                "last_24": _extract_series_block(eval_df.tail(24), max_points=24),
                "last_7d": _extract_series_block(df_7d, max_points=140),
                "last_30d": _extract_series_block(df_30d, max_points=140),
            },
            "oor_by_param": oor_by_param,
            "correlation": _compute_correlation(clean_df),
            "scatter_sample": _compute_scatter_sample(clean_df, max_points=200),
            "do_eval": do_eval_payload,
            "anomaly_inspector": anom_samples,
            "abnormal_summary": abnormal_summary,
            "missing_counts": missing_counts,
            "histograms": _compute_histograms(clean_df),
            "preview": _serialize_preview_rows(clean_df, limit=25),
        })

    # Pond Profiles & KMeans Clustering
    profiles_df = aggregate_pond_profiles(data_dir)
    clustered_df, cluster_info, _, _ = cluster_ponds(profiles_df, n_clusters=3)

    profiles_payload = []
    if not profiles_df.empty:
        for _, r in profiles_df.iterrows():
            obj: Dict[str, Any] = {
                "pond_id": str(r["pond_id"]),
                "display_name": str(r["display_name"]),
                "records_count": int(r["records_count"]),
            }
            for col in profiles_df.columns:
                if col not in obj:
                    obj[col] = _clean_num(r[col], 2)
            profiles_payload.append(obj)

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

    scaler_stats = {}
    if iso_s is not None and iso_f:
        scaler_stats = {
            "features": iso_f,
            "mean": [round(float(x), 4) for x in iso_s.mean_],
            "scale": [round(float(x), 4) for x in iso_s.scale_],
        }

    payload = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "registry": registry,
        "thresholds": THRESHOLDS,
        "isolation_scaler": scaler_stats,
        "datasets": datasets_payload,
        "pond_profiles": profiles_payload,
        "pond_clusters": {
            "explained_variance_pct": cluster_info.get("explained_variance_pct"),
            "ponds": clusters_payload,
            "details": cluster_info.get("cluster_details", {}),
        },
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported {len(datasets_payload)} datasets, {len(profiles_payload)} pond profiles -> {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
