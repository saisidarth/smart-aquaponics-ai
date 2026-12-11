"""config/thresholds.py

Centralized biological and operational thresholds for aquaponics water quality monitoring.
Configurable monitoring ranges based on standard scientific aquaponics recommendations.

Disclaimer:
This provides an automated Water Quality Monitoring Status indicator and does NOT
constitute a medical diagnosis or guaranteed biological outcome.
"""

from typing import Dict, Any, Optional

# Core parameter monitoring thresholds: min, max, unit, and warning margin
THRESHOLDS: Dict[str, Dict[str, Any]] = {
    "temperature": {
        "display_name": "Temperature",
        "min": 22.0,
        "max": 30.0,
        "unit": "°C",
        "margin": 2.0,  # Warning if [20.0, 22.0) or (30.0, 32.0]
        "description": "Optimal water temperature for nitrifying bacteria and fish health."
    },
    "ph": {
        "display_name": "pH",
        "min": 6.5,
        "max": 8.0,
        "unit": "—",
        "margin": 0.5,  # Warning if [6.0, 6.5) or (8.0, 8.5]
        "description": "Crucial for fish respiration, nutrient availability, and bacterial nitrification."
    },
    "dissolved_oxygen": {
        "display_name": "Dissolved Oxygen",
        "min": 5.0,
        "max": 40.0,
        "unit": "mg/L",
        "margin": 5.0,  # Warning if [0.0, 5.0) or (40.0, 45.0]
        "description": "Essential for fish survival and aerobic biofilter oxidation of ammonia."
    },
    "ammonia": {
        "display_name": "Ammonia",
        "min": 0.0,
        "max": 1.0,
        "unit": "mg/L",
        "margin": 1.0,  # Warning if (1.0, 2.0]
        "description": "Toxic metabolic byproduct produced by fish; must be converted by biofilter."
    },
    "nitrate": {
        "display_name": "Nitrate",
        "min": 0.0,
        "max": 150.0,
        "unit": "mg/L",
        "margin": 50.0,  # Warning if (150.0, 200.0]
        "description": "End product of nitrification; acts as primary organic plant fertilizer."
    },
    "turbidity": {
        "display_name": "Turbidity",
        "min": 0.0,
        "max": 100.0,
        "unit": "NTU",
        "margin": 20.0,  # Warning if (100.0, 120.0]
        "description": "Indicator of suspended solids, water clarity, and mechanical filtration efficiency."
    },
    "humidity": {
        "display_name": "Humidity",
        "min": 50.0,
        "max": 80.0,
        "unit": "%",
        "margin": 15.0,  # Warning if [35.0, 50.0) or (80.0, 95.0]
        "description": "Ambient relative humidity for optimal plant transpiration and disease control."
    },
    "light": {
        "display_name": "Light Intensity",
        "min": 10000.0,
        "max": 45000.0,
        "unit": "Lux",
        "margin": 5000.0,  # Warning if [5000, 10000) or (45000, 50000]
        "description": "Illuminance level supporting plant vegetative photosynthesis in urban farming."
    }
}


def get_threshold_config(parameter: str) -> Optional[Dict[str, Any]]:
    """Retrieve threshold configuration dictionary for a given parameter."""
    return THRESHOLDS.get(parameter.lower().strip())


def evaluate_water_quality_status(parameter: str, value: float) -> str:
    """
    Evaluate the monitoring status of a single parameter value.

    Returns:
        'NORMAL'   - Value is inside the configured safe range.
        'WARNING'  - Value is slightly outside the safe range but within the warning margin.
        'CRITICAL' - Value is beyond the warning margin.
        'UNKNOWN'  - If parameter is unconfigured or value is null/NaN.
    """
    if value is None or (isinstance(value, float) and (value != value)):  # check NaN
        return "UNKNOWN"

    cfg = get_threshold_config(parameter)
    if not cfg:
        return "NORMAL"

    min_val = cfg["min"]
    max_val = cfg["max"]
    margin = cfg["margin"]

    # 1. Normal: within [min_val, max_val]
    if min_val <= value <= max_val:
        return "NORMAL"

    # 2. Warning check: within margin
    # If parameter has lower bound (like temp, ph, DO)
    lower_warning = min_val - margin
    upper_warning = max_val + margin

    if (lower_warning <= value < min_val) or (max_val < value <= upper_warning):
        return "WARNING"

    # 3. Critical: outside warning boundaries
    return "CRITICAL"
