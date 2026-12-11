"""src/preprocessing.py

Data cleaning, validation, and chronological alignment for IoT aquaponics pond sensor records.
Adheres strictly to the rule of using real data without fabricating sensor values.
"""

from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np


def clean_pond_dataframe(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean an IoT pond dataset.
    
    Operations:
    1. Replaces inf and -inf with NaN.
    2. Coerces non-numeric strings in numeric sensor columns to NaN.
    3. Detects and removes exact duplicate rows.
    4. Drops rows where all relevant monitored sensor values are missing.
    5. Converts detected timestamp to chronological datetime (naive UTC/local).
    6. Returns cleaned DataFrame alongside a comprehensive cleaning audit.

    Returns:
        (cleaned_df, cleaning_audit_dict)
    """
    rows_before = len(df)
    df_clean = df.copy()
    if df_clean.columns.duplicated().any():
        df_clean = df_clean.loc[:, ~df_clean.columns.duplicated(keep="first")].copy()

    # Monitored parameters to sanitize if present
    default_sensor_cols = [
        "temperature", "ph", "dissolved_oxygen", "ammonia",
        "nitrate", "turbidity", "humidity", "light",
        "fish_length", "fish_weight", "population"
    ]
    if sensor_cols is None:
        sensor_cols = [c for c in default_sensor_cols if c in df_clean.columns]

    # 1. Detect and replace inf / -inf with NaN
    inf_count = 0
    coerced_invalid_count = 0

    for col in sensor_cols:
        if col in df_clean.columns:
            # Check for existing infs
            num_infs = np.isinf(pd.to_numeric(df_clean[col], errors="coerce")).sum()
            inf_count += int(num_infs)

            # Check if column has object/string values that fail numeric conversion
            if df_clean[col].dtype == "object":
                orig_notna = df_clean[col].notna().sum()
                num_series = pd.to_numeric(df_clean[col], errors="coerce")
                coerced_invalid_count += int(orig_notna - num_series.notna().sum())
                df_clean[col] = num_series
            else:
                df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

            # Replace inf / -inf with NaN
            df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)

    # 2. Detect & remove exact duplicate rows
    duplicates_count = int(df_clean.duplicated().sum())
    if duplicates_count > 0:
        df_clean = df_clean.drop_duplicates()

    # 3. Remove rows where all relevant sensor values are NaN
    if sensor_cols:
        empty_sensor_rows = df_clean[sensor_cols].isna().all(axis=1).sum()
        if empty_sensor_rows > 0:
            df_clean = df_clean.dropna(subset=sensor_cols, how="all")

    # 4. Handle timestamp conversion and sorting
    ts_col = None
    candidates = ["timestamp", "created_at", "datetime"]
    for c in candidates:
        if c in df_clean.columns:
            ts_col = c
            break

    if ts_col:
        try:
            # Handle mixed timezone strings like CET, UTC, ISO8601
            raw_ts = df_clean[ts_col].astype(str)
            raw_ts = raw_ts.str.replace(" CET", "+01:00", regex=False)
            raw_ts = raw_ts.str.replace(" UTC", "+00:00", regex=False)

            parsed_ts = pd.to_datetime(raw_ts, utc=True, errors="coerce")
            # Convert to tz-naive for consistent filtering and plotting
            df_clean[ts_col] = parsed_ts.dt.tz_localize(None)

            # Sort chronologically if valid timestamps exist
            valid_ts_count = df_clean[ts_col].notna().sum()
            if valid_ts_count > 0:
                df_clean = df_clean.sort_values(by=ts_col).reset_index(drop=True)
        except Exception:
            # If timestamp parsing fails, continue without crashing
            pass

    # 5. Calculate audit statistics
    rows_after = len(df_clean)
    missing_counts = {
        col: int(df_clean[col].isna().sum())
        for col in df_clean.columns
        if df_clean[col].isna().sum() > 0
    }

    audit = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duplicates_removed": duplicates_count,
        "missing_values": missing_counts,
        "total_missing_cells": int(df_clean.isna().sum().sum()),
        "invalid_values_handled": inf_count + coerced_invalid_count,
        "inf_values_count": inf_count,
        "coerced_invalid_count": coerced_invalid_count,
        "detected_timestamp": ts_col,
        "available_parameters": [c for c in default_sensor_cols if c in df_clean.columns],
        "date_min": str(df_clean[ts_col].min()) if ts_col and not df_clean.empty and df_clean[ts_col].notna().any() else None,
        "date_max": str(df_clean[ts_col].max()) if ts_col and not df_clean.empty and df_clean[ts_col].notna().any() else None,
    }

    return df_clean, audit


def filter_by_date_range(
    df: pd.DataFrame,
    start_date: Any,
    end_date: Any,
    timestamp_col: str = "timestamp"
) -> pd.DataFrame:
    """
    Filter the dataframe by a date or datetime range safely.
    If timestamp_col is absent or invalid, returns the original dataframe.
    """
    if timestamp_col not in df.columns or df.empty:
        return df

    if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        try:
            df = df.copy()
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
        except Exception:
            return df

    # Convert start_date and end_date to Timestamp
    try:
        ts_start = pd.to_datetime(start_date)
        # End date to end of day if only date is passed
        ts_end = pd.to_datetime(end_date)
        if hasattr(ts_end, "hour") and ts_end.hour == 0 and ts_end.minute == 0:
            ts_end = ts_end + pd.Timedelta(days=1, microseconds=-1)

        mask = (df[timestamp_col] >= ts_start) & (df[timestamp_col] <= ts_end)
        filtered = df.loc[mask]
        return filtered if not filtered.empty else df
    except Exception:
        return df


def detect_dataset_duplicates(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Detect duplicate rows and timestamps between existing training data and new dataset.
    Prevents duplicate or redundant records from polluting the training dataset.

    Returns:
        (valid_new_records_df, duplicate_audit_dict)
        where duplicate_audit_dict contains:
        - existing_rows (X)
        - new_rows (Y)
        - duplicate_rows (Z)
        - rows_added (Y - Z)
        - duplicate_timestamps_count
    """
    existing_rows = len(existing_df)
    new_rows = len(new_df)

    if existing_df.empty:
        # Check internal duplicates within new_df only
        internal_dups = int(new_df.duplicated().sum())
        clean_new = new_df.drop_duplicates().copy()
        return clean_new, {
            "existing_rows": 0,
            "new_rows": new_rows,
            "duplicate_rows": internal_dups,
            "rows_added": len(clean_new),
            "duplicate_timestamps_count": 0
        }

    # Find common columns to compare
    common_cols = [c for c in new_df.columns if c in existing_df.columns]
    # Filter to non-trivial columns
    compare_cols = [
        c for c in common_cols
        if not c.lower().startswith("unnamed") and c not in ["entry_id"]
    ]
    if not compare_cols:
        compare_cols = common_cols

    # Detect timestamp column if available
    ts_col = None
    for cand in ["timestamp", "datetime", "created_at", "date"]:
        if cand in compare_cols:
            ts_col = cand
            break

    dup_ts_count = 0
    if ts_col and existing_df[ts_col].notna().any() and new_df[ts_col].notna().any():
        existing_ts_set = set(existing_df[ts_col].dropna().astype(str))
        new_ts_series = new_df[ts_col].dropna().astype(str)
        dup_ts_mask = new_ts_series.isin(existing_ts_set)
        dup_ts_count = int(dup_ts_mask.sum())

    # Build exact matching indicator across compare_cols
    # 1. Internal duplicates within new_df
    new_clean = new_df.drop_duplicates(subset=compare_cols)
    internal_dups = new_rows - len(new_clean)

    # 2. Cross-dataset duplicate check against existing_df
    existing_tuples = set(existing_df[compare_cols].itertuples(index=False, name=None))
    new_is_duplicate = new_clean[compare_cols].apply(lambda r: tuple(r) in existing_tuples, axis=1)

    valid_new_df = new_clean[~new_is_duplicate].copy()
    rows_added = len(valid_new_df)
    total_duplicates = new_rows - rows_added

    audit = {
        "existing_rows": existing_rows,
        "new_rows": new_rows,
        "duplicate_rows": total_duplicates,
        "rows_added": rows_added,
        "internal_duplicates": internal_dups,
        "cross_dataset_duplicates": int(new_is_duplicate.sum()),
        "duplicate_timestamps_count": dup_ts_count,
        "compare_features": compare_cols
    }

    return valid_new_df, audit
