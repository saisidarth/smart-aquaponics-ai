"""src/data_loader.py

Robust CSV discovery, schema standardization, and dataset loading for
historical IoT aquaponics pond sensor records.
"""

import os
import glob
import re
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np


def discover_csv_files(data_dir: str = "data") -> List[Dict[str, Any]]:
    """
    Dynamically discover all CSV files in the specified directory.
    Never hardcodes pond files; handles any CSV dataset dynamically.

    Returns:
        List of dictionaries with metadata:
        [{'pond_name': 'IoTPond1', 'filename': 'IoTpond1.csv', 'path': 'data/IoTpond1.csv', 'size_bytes': ...}]
    """
    if not os.path.isdir(data_dir):
        return []

    pattern = os.path.join(data_dir, "*.csv")
    csv_paths = sorted(glob.glob(pattern))

    discovered = []
    for path in csv_paths:
        filename = os.path.basename(path)
        # Extract pond name from filename (e.g. IoTpond1 -> Pond 1, IoTPond12 -> Pond 12)
        base_name, _ = os.path.splitext(filename)
        match = re.search(r"pond\s*(\d+)", base_name, re.IGNORECASE)
        if match:
            pond_num = match.group(1)
            display_name = f"Pond {pond_num} ({filename})"
        else:
            display_name = f"{base_name} ({filename})"

        file_size = os.path.getsize(path)
        discovered.append({
            "pond_id": base_name,
            "display_name": display_name,
            "filename": filename,
            "path": path,
            "size_bytes": file_size,
            "size_mb": round(file_size / (1024 * 1024), 2)
        })

    return discovered


def _normalize_string(text: str) -> str:
    """Normalize column header: lowercase, strip, replace spaces/dashes with underscores."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[\s\-_]+", "_", cleaned)
    cleaned = re.sub(r"[^\w]", "", cleaned)  # Remove brackets, parentheses, units
    return cleaned


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize inconsistent column headers across disparate IoT pond datasets.
    Maps variations safely into standard canonical snake_case identifiers.
    Drops trailing unnamed artifact columns.
    """
    df = df.copy()

    # Drop known artifact columns that are completely or mostly empty
    cols_to_drop = [
        c for c in df.columns
        if c.lower().startswith("unnamed:") and (df[c].isna().sum() / len(df) > 0.8)
    ]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

    rename_map = {}

    for col in df.columns:
        norm = _normalize_string(col)

        # 1. Temperature
        if "temp" in norm:
            rename_map[col] = "temperature"

        # 2. pH
        elif norm == "ph" or norm.startswith("ph_") or norm.endswith("_ph"):
            rename_map[col] = "ph"

        # 3. Dissolved Oxygen (handles DISOLVED typo in ponds 10-12, DO, oxygen)
        elif any(k in norm for k in ["dissolved_oxygen", "disolved_oxygen", "oxygen"]) or norm in ["do", "d_o"]:
            rename_map[col] = "dissolved_oxygen"

        # 4. Ammonia (NH3, ammonia, ammonia_nitrogen)
        elif "ammonia" in norm or "nh3" in norm:
            rename_map[col] = "ammonia"

        # 5. Nitrate (NO3, nitrate)
        elif "nitrate" in norm or "no3" in norm:
            rename_map[col] = "nitrate"

        # 6. Turbidity
        elif "turbidity" in norm or "turb" in norm:
            rename_map[col] = "turbidity"

        # 7. Humidity
        elif "humidity" in norm or norm in ["hum", "rh"]:
            rename_map[col] = "humidity"

        # 8. Light / Lux
        elif any(k in norm for k in ["light", "lux", "luminosity", "par"]):
            rename_map[col] = "light"

        # 9. Fish Length (Length, Lenght typo in pond 11, total_length)
        elif any(k in norm for k in ["length", "lenght"]):
            rename_map[col] = "fish_length"

        # 10. Fish Weight
        elif any(k in norm for k in ["weight", "fish_weight"]):
            rename_map[col] = "fish_weight"

        # 11. Population
        elif "population" in norm or "pop" in norm:
            rename_map[col] = "population"

        # 12. Timestamp / Date / created_at / unnamed: 0 with datetime
        elif any(k in norm for k in ["created_at", "timestamp", "datetime"]):
            rename_map[col] = "timestamp"
        elif col.lower() == "unnamed: 0":
            # In IoTPond8, 'Unnamed: 0' contains ISO datetime strings
            sample = str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else ""
            if "t" in sample.lower() or ":" in sample:
                rename_map[col] = "timestamp"
        elif norm == "date":
            # Keep date as date column if timestamp not already mapped
            rename_map[col] = "date"

        # 13. Entry ID
        elif "entry" in norm or "id" in norm:
            rename_map[col] = "entry_id"

    df = df.rename(columns=rename_map)
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="first")].copy()
    return df


def detect_timestamp_column(df: pd.DataFrame) -> Optional[str]:
    """Detect the primary timestamp column in the dataframe."""
    candidates = ["timestamp", "created_at", "datetime", "date"]
    for c in candidates:
        if c in df.columns:
            return c

    # Fallback search
    for col in df.columns:
        if any(k in col.lower() for k in ["time", "date"]):
            return col
    return None


def detect_available_parameters(df: pd.DataFrame) -> List[str]:
    """
    Detect which standard monitored parameters are present in the dataframe.
    Standard sensor parameters: temperature, ph, dissolved_oxygen, ammonia, nitrate, turbidity, humidity, light.
    Biometric parameters: fish_length, fish_weight, population.
    """
    monitored = [
        "temperature",
        "ph",
        "dissolved_oxygen",
        "ammonia",
        "nitrate",
        "turbidity",
        "humidity",
        "light",
        "fish_length",
        "fish_weight",
        "population"
    ]
    return [p for p in monitored if p in df.columns]


def load_pond_data(file_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load, parse, and standardize a single pond CSV file.

    Returns:
        Tuple of (standardized_dataframe, info_dictionary)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    # Read CSV with low_memory=False to prevent DtypeWarnings
    df_raw = pd.read_csv(file_path, low_memory=False)

    original_cols = list(df_raw.columns)
    original_shape = df_raw.shape

    # Standardize columns
    df_std = standardize_columns(df_raw)

    ts_col = detect_timestamp_column(df_std)
    avail_params = detect_available_parameters(df_std)

    info = {
        "filename": os.path.basename(file_path),
        "raw_shape": original_shape,
        "raw_columns": original_cols,
        "standard_columns": list(df_std.columns),
        "timestamp_col": ts_col,
        "available_parameters": avail_params
    }

    return df_std, info
