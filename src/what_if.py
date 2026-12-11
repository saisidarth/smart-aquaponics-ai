"""src/what_if.py

Interactive educational What-If simulator engine.
Feeds user-adjusted parameters through trained models to simulate:
- Water Quality Status (Random Forest Classifier)
- Multivariate Anomaly Classification & Score (Isolation Forest)
- Predicted Dissolved Oxygen from Water Chemistry (Random Forest Regressor)
- Biological Risk & Limiting Factors

Guaranteed: Does NOT modify real datasets or retrain models.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from src.model_loader import load_classifier, load_isolation_forest, load_regressor
from config.thresholds import evaluate_water_quality_status, get_threshold_config


def run_what_if_simulation(
    temperature: float,
    ph: float,
    dissolved_oxygen: float,
    ammonia: float,
    nitrate: float,
    turbidity: float = 30.0
) -> Dict[str, Any]:
    """
    Run the simulated sensor values through persistent ML models.
    """
    sim_data = {
        "temperature": temperature,
        "ph": ph,
        "dissolved_oxygen": dissolved_oxygen,
        "ammonia": ammonia,
        "nitrate": nitrate,
        "turbidity": turbidity
    }

    # 1. Individual rule-based status
    param_statuses = {
        param: evaluate_water_quality_status(param, val)
        for param, val in sim_data.items()
    }

    # 2. Water Quality Classifier (Random Forest)
    clf_m, clf_s, clf_f = load_classifier()
    predicted_status = "Unknown"
    status_probabilities = {}
    if clf_m is not None and clf_f:
        try:
            x_clf = np.array([[sim_data.get(f, 0.0) for f in clf_f]], dtype=float)
            if clf_s is not None:
                x_clf = clf_s.transform(x_clf)
            clf_pred = clf_m.predict(x_clf)[0]
            predicted_status = str(clf_pred)
            if hasattr(clf_m, "predict_proba"):
                probs = clf_m.predict_proba(x_clf)[0]
                status_probabilities = {
                    cls_name: round(float(prob) * 100, 1)
                    for cls_name, prob in zip(clf_m.classes_, probs)
                }
        except Exception:
            predicted_status = "Normal"

    # 3. Isolation Forest Anomaly Detection
    iso_m, iso_s, iso_f = load_isolation_forest()
    is_anomaly = False
    anomaly_score = 0.0
    if iso_m is not None and iso_s is not None and iso_f:
        try:
            x_iso = np.array([[sim_data.get(f, 0.0) for f in iso_f]], dtype=float)
            x_iso_scaled = iso_s.transform(x_iso)
            iso_pred = iso_m.predict(x_iso_scaled)[0]
            is_anomaly = (iso_pred == -1)
            raw_score = float(iso_m.decision_function(x_iso_scaled)[0])
            # Higher score = more anomalous (inverted decision function)
            anomaly_score = round(max(0.0, min(100.0, (0.2 - raw_score) * 200.0)), 1)
        except Exception:
            is_anomaly = False

    # 4. DO Regressor (predict DO from temp, ph, turbidity, ammonia, nitrate)
    reg_m, reg_f = load_regressor()
    predicted_do = None
    if reg_m is not None and reg_f:
        try:
            x_reg = np.array([[sim_data.get(f, 0.0) for f in reg_f]], dtype=float)
            reg_pred = float(reg_m.predict(x_reg)[0])
            predicted_do = round(reg_pred, 2)
        except Exception:
            predicted_do = None

    # 5. Biological Explanations & Key Risk Factors
    risk_factors = []
    if ammonia > 1.0:
        risk_factors.append("Ammonia toxicity: > 1.0 mg/L impairs fish gill respiration and damages nitrifying biofilm.")
    if ph < 6.5:
        risk_factors.append("Acidic pH (< 6.5) suppresses Nitrosomonas and Nitrobacter bacteria, stalling nitrification.")
    elif ph > 8.0:
        risk_factors.append("Alkaline pH (> 8.0) shifts ionized ammonium (NH4+) into deadly un-ionized ammonia (NH3).")
    if dissolved_oxygen < 5.0:
        risk_factors.append("Hypoxic Dissolved Oxygen (< 5.0 mg/L) causes acute fish respiratory distress.")
    if temperature > 30.0:
        risk_factors.append("High Temperature (> 30°C) decreases oxygen solubility and accelerates fish metabolic stress.")
    elif temperature < 22.0:
        risk_factors.append("Low Temperature (< 22°C) significantly slows bacterial biological oxidation.")
    if nitrate > 150.0:
        risk_factors.append("High Nitrate (> 150 mg/L) indicates excessive nutrient accumulation; water top-off needed.")

    if not risk_factors:
        risk_factors.append("All simulated parameters are within harmonious biological equilibrium.")

    # Calculate overall risk level (0 - 100)
    risk_score = 0
    if predicted_status == "Critical" or any(s == "CRITICAL" for s in param_statuses.values()):
        risk_score = 85
        risk_level = "High Risk (Critical)"
    elif predicted_status == "Warning" or any(s == "WARNING" for s in param_statuses.values()) or is_anomaly:
        risk_score = 50
        risk_level = "Moderate Caution"
    else:
        risk_score = 15
        risk_level = "Low Risk (Safe)"

    return {
        "simulated_inputs": sim_data,
        "parameter_statuses": param_statuses,
        "predicted_status": predicted_status,
        "status_probabilities": status_probabilities,
        "is_anomaly": is_anomaly,
        "anomaly_score": anomaly_score,
        "predicted_do": predicted_do,
        "do_difference": round(dissolved_oxygen - predicted_do, 2) if predicted_do is not None else 0.0,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "risk_factors": risk_factors
    }
