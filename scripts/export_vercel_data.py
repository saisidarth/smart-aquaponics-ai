"""scripts/export_vercel_data.py

Exports a comprehensive, 100% real-data JSON snapshot (`public/data/telemetry_snapshot.json`)
covering all 13 views of `app.py` for the Vercel-hosted Control Center.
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

CORE_PARAMS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "ammonia",
    "nitrate",
    "turbidity",
]


def _clean_num(val: Any, digits: int = 3) -> Any:
    if val is None:
        return None
    try:
        if pd.isna(val) or (isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val))):
            return None
    except Exception:
        pass
    if isinstance(val, (np.floating, float)):
        return round(float(val), digits)
    if isinstance(val, (np.integer, int)):
        return int(val)
    return val


def _format_ts(val: Any) -> str:
    if pd.isna(val):
        return "Sequential"
    try:
        return pd.Timestamp(val).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(val)


def _extract_timeseries_slice(df: pd.DataFrame, ts_col: str | None, max_points: int = 140) -> Dict[str, Any]:
    if df.empty:
        return {"labels": [], "series": {}, "anomalies": []}

    n = len(df)
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        sampled = df.iloc[idx]
    else:
        sampled = df

    if ts_col and ts_col in sampled.columns and pd.api.types.is_datetime64_any_dtype(sampled[ts_col]):
        labels = [_format_ts(v) for v in sampled[ts_col].tolist()]
    else:
        labels = [f"Rec {i + 1}" for i in range(len(sampled))]

    series: Dict[str, List[Any]] = {}
    for p in list(THRESHOLDS.keys()):
        if p in sampled.columns:
            series[p] = [_clean_num(v, 2) for v in sampled[p].tolist()]

    anom_flags = []
    if "anomaly" in sampled.columns:
        anom_flags = [1 if a == "Anomaly" else 0 for a in sampled["anomaly"].tolist()]

    return {"labels": labels, "series": series, "anomalies": anom_flags}


def _extract_windows(df: pd.DataFrame, ts_col: str | None) -> Dict[str, Any]:
    work = df.copy()
    if ts_col and pd.api.types.is_datetime64_any_dtype(work[ts_col]):
        work = work.sort_values(ts_col)

    windows: Dict[str, Any] = {
        "All data": _extract_timeseries_slice(work, ts_col, max_points=140),
        "Last 24 observations": _extract_timeseries_slice(work.tail(24), ts_col, max_points=24),
    }
    if ts_col and pd.api.types.is_datetime64_any_dtype(work[ts_col]) and not work[ts_col].dropna().empty:
        max_ts = work[ts_col].max()
        w7 = work[work[ts_col] >= (max_ts - pd.Timedelta(days=7))]
        w30 = work[work[ts_col] >= (max_ts - pd.Timedelta(days=30))]
        windows["Last 7 days"] = _extract_timeseries_slice(w7 if not w7.empty else work.tail(140), ts_col, max_points=140)
        windows["Last 30 days"] = _extract_timeseries_slice(w30 if not w30.empty else work.tail(250), ts_col, max_points=140)
    else:
        windows["Last 7 days"] = _extract_timeseries_slice(work.tail(168), ts_col, max_points=140)
        windows["Last 30 days"] = _extract_timeseries_slice(work.tail(720), ts_col, max_points=140)
    return windows


def _extract_correlation(df: pd.DataFrame) -> Dict[str, Any]:
    cols = [p for p in THRESHOLDS.keys() if p in df.columns and pd.api.types.is_numeric_dtype(df[p])]
    if len(cols) < 2:
        return {"labels": [], "z": []}
    corr = df[cols].corr().round(2).fillna(0.0)
    return {
        "labels": [THRESHOLDS[c]["display_name"] for c in cols],
        "z": corr.values.tolist(),
    }


def _extract_anomaly_inspector(
    eval_df: pd.DataFrame,
    raw_clean_df: pd.DataFrame,
    iso_f: List[str],
    ts_col: str | None,
) -> Dict[str, Any]:
    anom_rows = eval_df[eval_df.get("anomaly", "Normal") == "Anomaly"]
    feats = [f for f in (iso_f or CORE_PARAMS) if f in eval_df.columns]

    samples = []
    if not anom_rows.empty:
        means = {f: float(raw_clean_df[f].mean()) for f in feats if raw_clean_df[f].notna().any()}
        stds = {
            f: (float(raw_clean_df[f].std()) if raw_clean_df[f].std() and raw_clean_df[f].std() > 0 else 1.0)
            for f in feats
        }
        for idx_r, row in anom_rows.head(35).iterrows():
            ts_str = _format_ts(row[ts_col]) if (ts_col and ts_col in row) else f"Index #{idx_r}"
            details = []
            top_driver = None
            max_z = -1.0
            for f in feats:
                if f not in row or pd.isna(row[f]):
                    continue
                val = float(row[f])
                cfg = get_threshold_config(f)
                z = abs((val - means.get(f, val)) / stds.get(f, 1.0))
                dname = cfg["display_name"] if cfg else f.title()
                unit = cfg["unit"] if cfg else ""
                if z > max_z:
                    max_z = z
                    top_driver = {
                        "parameter": dname,
                        "observed": round(val, 2),
                        "mean": round(means.get(f, val), 2),
                        "z_score": round(z, 2),
                        "unit": unit,
                    }
                details.append({
                    "parameter": dname,
                    "observed": f"{val:.2f} {unit}".strip(),
                    "safe_range": f"{cfg['min']} – {cfg['max']} {unit}".strip() if cfg else "—",
                    "evaluation": evaluate_water_quality_status(f, val),
                })

            samples.append({
                "index": int(idx_r),
                "label": f"Observation #{idx_r} — {ts_str}",
                "timestamp": ts_str,
                "anomaly_score": _clean_num(row.get("anomaly_score"), 3),
                "top_driver": top_driver,
                "details": details,
            })

    global_dev = []
    abn_df = summarize_abnormal_features(eval_df, feature_cols=feats or None)
    if not abn_df.empty:
        for _, r in abn_df.iterrows():
            global_dev.append({
                "display_name": r.get("display_name", ""),
                "normal_mean": _clean_num(r.get("normal_mean"), 2),
                "anomaly_mean": _clean_num(r.get("anomaly_mean"), 2),
                "mean_z_score_deviation": _clean_num(r.get("mean_z_score_deviation"), 2),
                "max_z_score_deviation": _clean_num(r.get("max_z_score_deviation"), 2),
            })

    return {"samples": samples, "global_deviations": global_dev}


def _extract_do_evaluation(
    df: pd.DataFrame,
    reg_m: Any,
    reg_f: List[str],
    ts_col: str | None,
) -> Dict[str, Any]:
    if reg_m is None or not reg_f:
        return {"available": False, "message": "Regressor not loaded."}

    X_reg, idx_reg, s_reg = prepare_inference_features(df, reg_f)
    if X_reg is None:
        return {"available": False, "message": s_reg.get("message", "Incompatible features.")}

    # Subsample evaluation for fast snapshot export if huge, keeping full metrics accurate on up to 25k rows
    if len(X_reg) > 25000:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(X_reg), size=25000, replace=False)
        X_eval = X_reg[sel]
        idx_eval = idx_reg[sel]
    else:
        X_eval = X_reg
        idx_eval = idx_reg

    preds = reg_m.predict(X_eval)
    has_gt = "dissolved_oxygen" in df.columns and df.loc[idx_eval, "dissolved_oxygen"].notna().sum() > 5
    if not has_gt:
        return {
            "available": True,
            "has_ground_truth": False,
            "mean_predicted_do": round(float(np.mean(preds)), 2),
            "median_predicted_do": round(float(np.median(preds)), 2),
        }

    y_true = df.loc[idx_eval, "dissolved_oxygen"].values
    metrics = evaluate_regressor(y_true, preds)

    # Sample 220 scatter points
    n_pts = min(220, len(y_true))
    pt_idx = np.linspace(0, len(y_true) - 1, n_pts, dtype=int)
    scatter = [
        {"actual": round(float(y_true[i]), 2), "predicted": round(float(preds[i]), 2)}
        for i in pt_idx
    ]
    residuals = (y_true - preds)
    res_sample = [round(float(residuals[i]), 2) for i in pt_idx]

    # Sample 25 table rows
    table_rows = []
    for i in pt_idx[:25]:
        row_idx = idx_eval[i]
        r = df.loc[row_idx]
        rec = {
            "timestamp": _format_ts(r[ts_col]) if (ts_col and ts_col in r) else f"#{row_idx}",
            "actual_do": round(float(y_true[i]), 2),
            "predicted_do": round(float(preds[i]), 2),
        }
        for feat in reg_f:
            rec[feat] = _clean_num(r.get(feat), 2)
        table_rows.append(rec)

    return {
        "available": True,
        "has_ground_truth": True,
        "r2_score": metrics["r2_score"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "validation_records": int(len(y_true)),
        "scatter": scatter,
        "residuals": res_sample,
        "table_rows": table_rows,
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
    ordered_items: List[Dict[str, Any]] = []
    combined_item = next((d for d in discovered if d["filename"] == "combined_training_data.csv"), None)
    if combined_item:
        ordered_items.append({**combined_item, "display_name": f"Combined Training Data ({registry.get('dataset_version', 'v6')})"})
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
                raw_dec = iso_m.decision_function(X_iso)
                eval_df.loc[idx_iso, "anomaly_score"] = np.round(
                    1.0 - (raw_dec - raw_dec.min()) / max(1e-6, (raw_dec.max() - raw_dec.min())), 3
                )

        health = compute_system_health(clean_df, anomaly_pct=anom_pct)
        stats_df = compute_summary_stats(clean_df)
        viol_df = count_threshold_violations(clean_df)
        dq = compute_data_quality_report(clean_df)
        nutrient = compute_nutrient_health(clean_df)
        alerts = generate_system_alerts(clean_df, violations_df=viol_df, anomaly_pct=anom_pct)
        summary_nl = generate_what_is_happening_now(
            clean_df, health_dict=health, stats_df=stats_df, violations_df=viol_df, anomaly_pct=anom_pct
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

        # KPI cards with % change vs -20th observation + last 40 sparkline values
        kpis_raw = kpi_values(clean_df)
        kpis_enriched = []
        for k in kpis_raw:
            p = k["parameter"]
            s_vals = clean_df[p].dropna()
            change_str = "● Stable"
            if len(s_vals) > 20:
                prev_val = float(s_vals.iloc[-20])
                cur_val = float(s_vals.iloc[-1])
                diff_pct = ((cur_val - prev_val) / max(0.01, abs(prev_val))) * 100.0
                change_str = f"↑ {diff_pct:+.1f}% vs prev" if diff_pct >= 0 else f"↓ {diff_pct:+.1f}% vs prev"
            kpis_enriched.append({
                "parameter": p,
                "display_name": k["display_name"],
                "unit": k["unit"],
                "latest_value": _clean_num(k["latest_value"], 2),
                "average_value": _clean_num(k["average_value"], 2),
                "status": k["status"],
                "change_str": change_str,
                "sparkline": [_clean_num(v, 2) for v in s_vals.tail(40).tolist()],
            })

        stats_records = [
            {
                "parameter": r["parameter"],
                "display_name": r["display_name"],
                "unit": r["unit"],
                "count": int(r["count"]),
                "mean": _clean_num(r["mean"], 2),
                "std": _clean_num(r["std"], 2),
                "min": _clean_num(r["min"], 2),
                "max": _clean_num(r["max"], 2),
                "cv": _clean_num(r["cv"], 3),
            }
            for _, r in stats_df.iterrows()
        ] if not stats_df.empty else []

        viol_records = [
            {
                "parameter": r["parameter"],
                "display_name": r["display_name"],
                "safe_range": r["safe_range"],
                "unit": r["unit"],
                "latest_value": _clean_num(r.get("latest_value"), 2),
                "current_status": r.get("current_status", "UNKNOWN"),
                "total_records": int(r["total_records"]),
                "normal_count": int(r["normal_count"]),
                "warning_count": int(r["warning_count"]),
                "critical_count": int(r["critical_count"]),
                "violation_percentage": _clean_num(r["violation_percentage"], 2),
            }
            for _, r in viol_df.iterrows()
        ] if not viol_df.empty else []

        # Out-of-range sample rows across core sensors (up to 40)
        oor_rows = []
        avail_core = [p for p in CORE_PARAMS if p in eval_df.columns]
        if avail_core:
            oor_mask = pd.Series(False, index=eval_df.index)
            for p in avail_core:
                cfg = THRESHOLDS[p]
                oor_mask = oor_mask | (eval_df[p] < cfg["min"]) | (eval_df[p] > cfg["max"])
            oor_slice = eval_df.loc[oor_mask].head(40)
            for idx_r, r in oor_slice.iterrows():
                rec = {"timestamp": _format_ts(r[ts_col]) if (ts_col and ts_col in r) else f"#{idx_r}"}
                for p in avail_core:
                    rec[p] = _clean_num(r.get(p), 2)
                rec["anomaly"] = r.get("anomaly", "Normal")
                oor_rows.append(rec)

        # Missing counts & preview rows for Dataset Explorer
        null_counts = [{"feature": str(c), "missing": int(v)} for c, v in clean_df.isna().sum().items()]
        preview_cols = [c for c in ([ts_col] + list(THRESHOLDS.keys())) if c and c in clean_df.columns]
        preview_cols = list(dict.fromkeys(preview_cols))[:10]
        preview_rows = []
        for idx_r, r in clean_df[preview_cols].head(30).iterrows():
            rec = {}
            for c in preview_cols:
                rec[c] = _format_ts(r[c]) if c == ts_col else _clean_num(r[c], 2)
            preview_rows.append(rec)

        # Sampled distribution values (up to 250 values per numeric column)
        distributions: Dict[str, List[float]] = {}
        for p in avail_core:
            vals = clean_df[p].dropna()
            if not vals.empty:
                if len(vals) > 250:
                    vals = vals.sample(n=250, random_state=42)
                distributions[p] = [_clean_num(v, 2) for v in vals.tolist()]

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
            "column_count": int(len(clean_df.columns)),
            "columns": [str(c) for c in clean_df.columns],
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
                "missing_cells": int(dq.get("missing_cells", 0)),
                "missing_pct": _clean_num(dq.get("missing_pct"), 2),
                "total_cells": int(dq.get("total_cells", 0)),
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
            "kpis": kpis_enriched,
            "summary_narrative": summary_nl,
            "alerts": alerts[:8],
            "insights": insights,
            "stats": stats_records,
            "violations": viol_records,
            "correlation": _extract_correlation(clean_df),
            "windows": _extract_windows(eval_df, ts_col),
            "out_of_range_sample": oor_rows,
            "anomaly_inspector": _extract_anomaly_inspector(eval_df, clean_df, iso_f, ts_col),
            "do_eval": _extract_do_evaluation(clean_df, reg_m, reg_f, ts_col),
            "explorer": {
                "missing_counts": null_counts,
                "preview_cols": preview_cols,
                "preview_rows": preview_rows,
                "distributions": distributions,
            },
        })

    # Pond clustering + profiles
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
                "temperature_std": _clean_num(r.get("temperature_std"), 2),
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
        "pond_clusters": {
            "explained_variance_pct": cluster_info.get("explained_variance_pct"),
            "ponds": clusters_payload,
            "details": cluster_info.get("cluster_details", {}),
        },
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported {len(datasets_payload)} full datasets, {len(clusters_payload)} pond profiles -> {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
