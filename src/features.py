"""
features.py
-----------
All feature engineering logic for the AI IRCTC project.
Call `engineer_delay_features(df)` to produce a model-ready DataFrame.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


# ─── Season helper ────────────────────────────────────────────────────────────

def _get_season(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Summer"
    elif month in [6, 7, 8, 9]:
        return "Monsoon"
    else:
        return "Post-Monsoon"


# ─── Major Indian Railways festival / holiday windows (month, day ranges) ─────

HOLIDAY_WINDOWS = [
    (10, 1,  10, 31),   # Navratri / Dussehra / Diwali
    (11, 1,  11, 10),   # Chhath Puja
    (3,  20, 3,  31),   # Holi window
    (4,  1,  4,  15),   # Ram Navami / Baisakhi
    (5,  15, 6,  15),   # Summer vacations
    (12, 20, 1,  5),    # Christmas / New Year
]


def _is_holiday(month: int, day: int) -> int:
    for m1, d1, m2, d2 in HOLIDAY_WINDOWS:
        if (month == m1 and day >= d1) or (month == m2 and day <= d2):
            return 1
    return 0


# ─── Core: Delay dataset feature engineering ──────────────────────────────────

def engineer_delay_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms raw delay dataset into a model-ready DataFrame.
    Handles both real Kaggle column names and common alternatives.
    """
    df = df.copy()

    # ── 1. Date / time features ──────────────────────────────────────────────
    date_col = _find_column(df, ["date", "journey_date", "travel_date", "Date"])
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df["month"]       = df[date_col].dt.month
        df["day_of_week"] = df[date_col].dt.dayofweek   # 0=Mon, 6=Sun
        df["is_weekend"]  = df["day_of_week"].isin([5, 6]).astype(int)
        df["day"]         = df[date_col].dt.day
    elif "month" not in df.columns:
        print("[features] WARNING: No date column found — skipping time features")

    # ── 2. Season ─────────────────────────────────────────────────────────────
    if "season" not in df.columns and "month" in df.columns:
        df["season"] = df["month"].apply(_get_season)

    # ── 3. Fog season flag (North India, Dec-Jan) ─────────────────────────────
    if "month" in df.columns:
        df["is_fog_season"] = df["month"].isin([12, 1]).astype(int)

    # ── 4. Holiday week flag ──────────────────────────────────────────────────
    if "month" in df.columns and "day" in df.columns:
        df["is_holiday_week"] = df.apply(
            lambda r: _is_holiday(int(r["month"]), int(r["day"])), axis=1
        )

    # ── 5. Delay lag (propagation effect) ────────────────────────────────────
    delay_col = _find_column(df, ["delay_minutes", "delay", "delay_at_station",
                                   "historical_delay", "avg_delay"])
    if delay_col and delay_col != "delay_lag_prev":
        df = df.sort_values([c for c in ["train_no", "train_number", date_col or "date"]
                             if c in df.columns])
        df["delay_lag_prev"] = df[delay_col].shift(1).fillna(0)

    # ── 6. Categorical encoding ───────────────────────────────────────────────
    cat_cols = _find_columns(df, [
        "train_type", "zone", "class", "travel_class", "quota",
        "season", "weather_condition", "route_congestion", "station_category"
    ])
    le = LabelEncoder()
    for col in cat_cols:
        if df[col].dtype == object:
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))

    # ── 7. Drop raw categorical (keep encoded) ────────────────────────────────
    df = _drop_if_exists(df, cat_cols)

    print(f"[features] Delay feature engineering complete — shape: {df.shape}")
    return df


# ─── Core: PNR dataset feature engineering ────────────────────────────────────

def engineer_pnr_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms raw PNR confirmation dataset into a model-ready DataFrame.
    """
    df = df.copy()

    # Booking lead time
    for col in ["booking_date", "journey_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if "booking_date" in df.columns and "journey_date" in df.columns:
        df["days_to_departure"] = (df["journey_date"] - df["booking_date"]).dt.days
        df["days_to_departure"] = df["days_to_departure"].clip(lower=0)

    # WL ratio (current WL / max WL seen on that route)
    wl_col = _find_column(df, ["waitlist_number", "wl_number", "current_wl", "wl"])
    if wl_col:
        wl_max = df[wl_col].max()
        df["wl_ratio"] = df[wl_col] / (wl_max + 1e-6)

    # Encode categoricals
    cat_cols = _find_columns(df, [
        "train_type", "travel_class", "quota_type", "quota", "zone"
    ])
    le = LabelEncoder()
    for col in cat_cols:
        if df[col].dtype == object:
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
    df = _drop_if_exists(df, cat_cols)

    print(f"[features] PNR feature engineering complete — shape: {df.shape}")
    return df


# ─── Helper utilities ──────────────────────────────────────────────────────────

def _find_column(df: pd.DataFrame, candidates: list) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _find_columns(df: pd.DataFrame, candidates: list) -> list:
    return [c for c in candidates if c in df.columns]


def _drop_if_exists(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    return df.drop(columns=[c for c in cols if c in df.columns], errors="ignore")
