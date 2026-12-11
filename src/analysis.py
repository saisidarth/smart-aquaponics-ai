"""src/analysis.py

Statistical data analysis, KPI calculation, and threshold-based water quality assessment.
All status evaluations reflect Water Quality Monitoring Status (not medical or biological guarantees).
"""

from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

from config.thresholds import THRESHOLDS, evaluate_water_quality_status, get_threshold_config


def water_quality_status(parameter: str, value: float) -> str:
    """
    Evaluate Water Quality Monitoring Status for a parameter value.
    Returns: 'NORMAL', 'WARNING', or 'CRITICAL'
    """
    return evaluate_water_quality_status(parameter, value)


def compute_summary_stats(
    df: pd.DataFrame,
    parameters: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculate summary statistics dynamically for available parameters.
    Calculates: Mean, Median, Minimum, Maximum, Standard Deviation, and Valid Count.
    """
    if parameters is None:
        parameters = [p for p in THRESHOLDS.keys() if p in df.columns]

    rows = []
    for param in parameters:
        if param not in df.columns:
            continue
        series = df[param].dropna()
        if series.empty:
            continue

        cfg = get_threshold_config(param)
        unit = cfg["unit"] if cfg else ""
        display = cfg["display_name"] if cfg else param.replace("_", " ").title()

        mean_val = float(series.mean())
        std_val = float(series.std()) if len(series) > 1 else 0.0
        cv_val = (std_val / mean_val) if abs(mean_val) > 1e-9 else 0.0

        rows.append({
            "parameter": param,
            "display_name": display,
            "unit": unit,
            "count": int(len(series)),
            "mean": round(mean_val, 3),
            "median": round(float(series.median()), 3),
            "std": round(std_val, 3),
            "min": round(float(series.min()), 3),
            "max": round(float(series.max()), 3),
            "cv": round(cv_val, 4)
        })

    return pd.DataFrame(rows)


def kpi_values(
    df: pd.DataFrame,
    parameters: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    Calculate latest value, average, and water quality monitoring status for KPI cards.
    """
    if parameters is None:
        parameters = [p for p in THRESHOLDS.keys() if p in df.columns]

    kpi_list = []
    for param in parameters:
        if param not in df.columns:
            continue
        series = df[param].dropna()
        if series.empty:
            continue

        cfg = get_threshold_config(param)
        unit = cfg["unit"] if cfg else ""
        display = cfg["display_name"] if cfg else param.replace("_", " ").title()

        latest_val = float(series.iloc[-1])
        avg_val = float(series.mean())
        status = water_quality_status(param, latest_val)

        # Status indicator emojis
        indicator = "🟢" if status == "NORMAL" else ("🟡" if status == "WARNING" else "🔴")

        kpi_list.append({
            "parameter": param,
            "display_name": display,
            "unit": unit,
            "latest_value": round(latest_val, 2),
            "average_value": round(avg_val, 2),
            "status": status,
            "indicator": indicator,
            "safe_min": cfg["min"] if cfg else None,
            "safe_max": cfg["max"] if cfg else None
        })

    return kpi_list


def count_threshold_violations(
    df: pd.DataFrame,
    parameters: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculate threshold violation counts and percentages dynamically.
    Differentiates between Safe (Normal), Warning, and Critical violations.
    """
    if parameters is None:
        parameters = [p for p in THRESHOLDS.keys() if p in df.columns]

    records = []
    for param in parameters:
        if param not in df.columns:
            continue
        series = df[param].dropna()
        if series.empty:
            continue

        cfg = get_threshold_config(param)
        if not cfg:
            continue

        min_val = cfg["min"]
        max_val = cfg["max"]
        margin = cfg["margin"]

        total_valid = len(series)

        # Normal condition
        is_normal = (series >= min_val) & (series <= max_val)
        normal_count = int(is_normal.sum())

        # Warning condition
        lower_warn = min_val - margin
        upper_warn = max_val + margin
        is_warning = ((series >= lower_warn) & (series < min_val)) | ((series > max_val) & (series <= upper_warn))
        warning_count = int(is_warning.sum())

        # Critical condition
        is_critical = (series < lower_warn) | (series > upper_warn)
        critical_count = int(is_critical.sum())

        violation_count = warning_count + critical_count
        violation_pct = round((violation_count / total_valid) * 100, 2) if total_valid > 0 else 0.0

        latest_val = float(series.iloc[-1])
        latest_status = water_quality_status(param, latest_val)

        records.append({
            "parameter": param,
            "display_name": cfg["display_name"],
            "unit": cfg["unit"],
            "safe_range": f"{min_val} - {max_val} {cfg['unit']}".strip(),
            "latest_value": round(latest_val, 2),
            "current_status": latest_status,
            "total_records": total_valid,
            "normal_count": normal_count,
            "warning_count": warning_count,
            "critical_count": critical_count,
            "violation_count": violation_count,
            "violation_percentage": violation_pct
        })

    return pd.DataFrame(records)
