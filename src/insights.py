"""src/insights.py

Automated Natural Language Insights generation based strictly on mathematical calculations.
Uses Coefficient of Variation (CV), statistical violations, and Isolation Forest outputs.
No hardcoded or fabricated statements.
"""

from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np


def interpret_cv(cv_value: float, param_name: str) -> Dict[str, str]:
    """
    Interpret stability of a sensor parameter using Coefficient of Variation (CV).
    CV < 0.05: relatively stable
    0.05 <= CV < 0.20: moderate variation
    CV >= 0.20: increased variation
    """
    display = param_name.replace("_", " ").title()
    pct_str = f"{round(cv_value * 100, 1)}%"

    if cv_value < 0.05:
        level = "STABLE"
        badge = "🟢"
        sentence = f"{display} remained relatively stable across the observation period (CV = {pct_str})."
    elif cv_value < 0.20:
        level = "MODERATE"
        badge = "🟡"
        sentence = f"{display} exhibited moderate variation during the monitored window (CV = {pct_str})."
    else:
        level = "HIGH_VARIATION"
        badge = "🔴"
        sentence = f"{display} showed increased variation (CV = {pct_str}), indicating noticeable operational fluctuations or environmental sensitivity."

    return {
        "level": level,
        "badge": badge,
        "text": sentence,
        "cv_value": cv_value
    }


def generate_natural_language_insights(
    summary_stats_df: pd.DataFrame,
    violations_df: pd.DataFrame,
    anomaly_metrics: Optional[Dict[str, Any]] = None,
    classifier_metrics: Optional[Dict[str, Any]] = None,
    regressor_metrics: Optional[Dict[str, Any]] = None
) -> Dict[str, List[Dict[str, str]]]:
    """
    Generate verifiable, data-grounded insights strictly from actual calculated statistics.

    Returns:
        Dictionary categorized into:
        - 'statistical_insights'
        - 'threshold_insights'
        - 'anomaly_insights'
        - 'ml_insights'
    """
    insights = {
        "statistical_insights": [],
        "threshold_insights": [],
        "anomaly_insights": [],
        "ml_insights": []
    }

    # 1. Statistical & Stability Insights from CV
    if not summary_stats_df.empty:
        for _, row in summary_stats_df.iterrows():
            param = row["parameter"]
            cv = row["cv"]
            interp = interpret_cv(cv, param)
            insights["statistical_insights"].append({
                "type": "stability",
                "badge": interp["badge"],
                "category": row["display_name"],
                "statement": interp["text"],
                "metric_detail": f"Mean: {row['mean']} {row['unit']}, Std: {row['std']} {row['unit']}"
            })

    # 2. Water Quality Threshold Violations
    if not violations_df.empty:
        for _, row in violations_df.iterrows():
            param_name = row["display_name"]
            violation_pct = row["violation_percentage"]
            total_viol = row["violation_count"]
            tot = row["total_records"]
            unit = row["unit"]
            safe_range = row["safe_range"]

            if total_viol == 0:
                insights["threshold_insights"].append({
                    "type": "compliance",
                    "badge": "🟢",
                    "category": param_name,
                    "statement": f"{param_name} maintained 100% compliance with configured safe limits ({safe_range}).",
                    "metric_detail": "0 violations observed."
                })
            else:
                crit = row.get("critical_count", 0)
                warn = row.get("warning_count", 0)
                badge = "🔴" if crit > 0 else "🟡"
                insights["threshold_insights"].append({
                    "type": "violation",
                    "badge": badge,
                    "category": param_name,
                    "statement": (
                        f"{param_name} exceeded the configured safe range in {violation_pct}% of valid observations "
                        f"({total_viol:,} out of {tot:,} records; {crit:,} critical, {warn:,} warning)."
                    ),
                    "metric_detail": f"Configured Safe Bounds: {safe_range}"
                })

    # 3. Anomaly Detection Insights
    if anomaly_metrics and anomaly_metrics.get("status") == "success":
        anom_count = anomaly_metrics["anomaly_records"]
        anom_pct = anomaly_metrics["anomaly_percentage"]
        tot_records = anomaly_metrics["total_records"]
        features_str = ", ".join([f.replace("_", " ").title() for f in anomaly_metrics["features_used"]])

        insights["anomaly_insights"].append({
            "type": "anomaly_summary",
            "badge": "⚡",
            "category": "Isolation Forest",
            "statement": (
                f"Isolation Forest identified {anom_count:,} potential statistical anomalies ({anom_pct}% of {tot_records:,} points) "
                f"across multivariate features ({features_str})."
            ),
            "metric_detail": f"Contamination Parameter: {anomaly_metrics.get('contamination', 0.05)}"
        })

    # 4. Machine Learning Insights
    if classifier_metrics and classifier_metrics.get("status") == "success":
        acc_pct = round(classifier_metrics["accuracy"] * 100, 2)
        f1 = classifier_metrics["f1_score"]
        classes_str = ", ".join(classifier_metrics["classes"])
        insights["ml_insights"].append({
            "type": "classification",
            "badge": "🎯",
            "category": "Random Forest Classifier",
            "statement": (
                f"Rule-derived supervised classifier learned water quality status partitions ({classes_str}) "
                f"with {acc_pct}% test accuracy (Macro F1 = {f1})."
            ),
            "metric_detail": f"Evaluated on {classifier_metrics['test_size']:,} held-out test records."
        })

    if regressor_metrics and regressor_metrics.get("status") == "success":
        r2 = regressor_metrics["r2_score"]
        mae = regressor_metrics["mae"]
        rmse = regressor_metrics["rmse"]
        insights["ml_insights"].append({
            "type": "regression",
            "badge": "📈",
            "category": "Dissolved Oxygen Regressor",
            "statement": (
                f"Random Forest Regressor predicted Dissolved Oxygen from auxiliary water parameters "
                f"with R² = {r2}, MAE = {mae} mg/L, and RMSE = {rmse} mg/L."
            ),
            "metric_detail": f"Trained on {regressor_metrics['total_records_used']:,} historical readings."
        })

    return insights
