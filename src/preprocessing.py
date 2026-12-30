"""Leakage-free data quality checks, feature engineering, and chronological splits.

Pure Python module (no Streamlit imports). Designed specifically for real
Open-Meteo Archive historical weather observations.
"""

from typing import Any

import numpy as np
import pandas as pd

TARGET_COLUMN = "target_precip_mm"

NUMERIC_FEATURES = (
    "precip_lag1",
    "precip_lag2",
    "precip_lag3",
    "precip_roll3_sum",
    "precip_roll7_sum",
    "precip_roll7_mean",
    "rain_streak_days",
    "temp_mean_lag1",
    "temp_range_lag1",
    "temp_diff_1d",
    "humidity_lag1",
    "humidity_roll3_mean",
    "humidity_diff_1d",
    "wind_max_lag1",
    "wind_roll3_mean",
    "pressure_msl_lag1",
    "pressure_msl_diff_1d",
    "pressure_msl_diff_3d",
    "doy_sin",
    "doy_cos",
    "month_sin",
    "month_cos",
    "latitude",
    "longitude",
    "elevation_m",
)

CATEGORICAL_FEATURES = ("city_name",)
ALL_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CORE_RAW_COLUMNS = (
    "date",
    "city_name",
    "display_label",
    "latitude",
    "longitude",
    "elevation_m",
    "temp_max_c",
    "temp_min_c",
    "temp_mean_c",
    "humidity_mean_pct",
    "precipitation_sum_mm",
    "wind_speed_max_kmh",
    "pressure_msl_mean_hpa",
)


def audit_raw_weather_data(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Run data quality checks on raw multi-city Open-Meteo archive data."""
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    missing_by_column = {
        col: int(df[col].isna().sum()) for col in CORE_RAW_COLUMNS if col in df.columns
    }
    duplicate_rows = int(df.duplicated(subset=["city_name", "date"]).sum())
    negative_precip = int((df["precipitation_sum_mm"] < 0).sum())
    negative_wind = int((df["wind_speed_max_kmh"] < 0).sum())
    invalid_humidity = int(
        ((df["humidity_mean_pct"] < 0) | (df["humidity_mean_pct"] > 100)).sum()
    )

    city_summary: dict[str, dict[str, Any]] = {}
    for city_name, group in df.groupby("city_name", sort=True):
        g = group.sort_values("date")
        date_diffs = g["date"].diff().dt.days.dropna()
        gap_count = int((date_diffs > 1).sum())
        precip = g["precipitation_sum_mm"].dropna()
        city_summary[str(city_name)] = {
            "rows": int(len(g)),
            "start_date": g["date"].min().strftime("%Y-%m-%d"),
            "end_date": g["date"].max().strftime("%Y-%m-%d"),
            "date_gaps": gap_count,
            "missing_core_cells": int(
                g[
                    [
                        "temp_mean_c",
                        "humidity_mean_pct",
                        "precipitation_sum_mm",
                        "wind_speed_max_kmh",
                        "pressure_msl_mean_hpa",
                    ]
                ]
                .isna()
                .sum()
                .sum()
            ),
            "wet_day_pct": round(float((precip >= 0.1).mean() * 100.0), 1)
            if len(precip)
            else 0.0,
            "mean_daily_precip_mm": round(float(precip.mean()), 2)
            if len(precip)
            else 0.0,
            "max_daily_precip_mm": round(float(precip.max()), 1)
            if len(precip)
            else 0.0,
        }

    return {
        "total_rows": int(len(df)),
        "city_count": int(df["city_name"].nunique()),
        "start_date": df["date"].min().strftime("%Y-%m-%d"),
        "end_date": df["date"].max().strftime("%Y-%m-%d"),
        "duplicate_city_date_rows": duplicate_rows,
        "negative_precip_rows": negative_precip,
        "negative_wind_rows": negative_wind,
        "invalid_humidity_rows": invalid_humidity,
        "missing_by_column": missing_by_column,
        "city_summary": city_summary,
    }


def _compute_rain_streak(shifted_precip: pd.Series) -> pd.Series:
    """Count consecutive rainy days (>= 0.1 mm) ending on the previous day."""
    is_wet = (shifted_precip >= 0.1).fillna(False).to_numpy()
    streaks = np.zeros(len(is_wet), dtype=float)
    running = 0.0
    for i, wet in enumerate(is_wet):
        if wet:
            running += 1.0
        else:
            running = 0.0
        streaks[i] = running
    return pd.Series(streaks, index=shifted_precip.index)


def build_rainfall_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly lag-based, leakage-free features for next-day rainfall.

    For each target row at date ``t``, every feature uses only information
    available on dates ``<= t - 1`` plus known calendar/location metadata.
    """
    required_missing = [c for c in CORE_RAW_COLUMNS if c not in raw_df.columns]
    if required_missing:
        raise ValueError(
            f"Raw dataset is missing required columns: {', '.join(required_missing)}"
        )

    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["city_name", "date"]).sort_values(
        ["city_name", "date"]
    )

    engineered_parts: list[pd.DataFrame] = []
    for _, group in df.groupby("city_name", sort=True):
        g = group.sort_values("date").reset_index(drop=True)

        # Past-only shifted series (day t never touches its own features).
        p1 = g["precipitation_sum_mm"].shift(1)
        p2 = g["precipitation_sum_mm"].shift(2)
        p3 = g["precipitation_sum_mm"].shift(3)
        t1 = g["temp_mean_c"].shift(1)
        t2 = g["temp_mean_c"].shift(2)
        t_range1 = (g["temp_max_c"] - g["temp_min_c"]).shift(1)
        h1 = g["humidity_mean_pct"].shift(1)
        h2 = g["humidity_mean_pct"].shift(2)
        w1 = g["wind_speed_max_kmh"].shift(1)
        pr1 = g["pressure_msl_mean_hpa"].shift(1)
        pr2 = g["pressure_msl_mean_hpa"].shift(2)
        pr4 = g["pressure_msl_mean_hpa"].shift(4)

        day_of_year = g["date"].dt.day_of_year.astype(float)
        month = g["date"].dt.month.astype(float)

        feat = pd.DataFrame(
            {
                "date": g["date"],
                "city_name": g["city_name"],
                "display_label": g["display_label"],
                "data_source": g.get("data_source", "OPEN_METEO_ARCHIVE"),
                "month_num": g["date"].dt.month,
                TARGET_COLUMN: g["precipitation_sum_mm"],
                "precip_lag1": p1,
                "precip_lag2": p2,
                "precip_lag3": p3,
                "precip_roll3_sum": p1.rolling(window=3, min_periods=3).sum(),
                "precip_roll7_sum": p1.rolling(window=7, min_periods=7).sum(),
                "precip_roll7_mean": p1.rolling(window=7, min_periods=7).mean(),
                "rain_streak_days": _compute_rain_streak(p1),
                "temp_mean_lag1": t1,
                "temp_range_lag1": t_range1,
                "temp_diff_1d": t1 - t2,
                "humidity_lag1": h1,
                "humidity_roll3_mean": h1.rolling(window=3, min_periods=3).mean(),
                "humidity_diff_1d": h1 - h2,
                "wind_max_lag1": w1,
                "wind_roll3_mean": w1.rolling(window=3, min_periods=3).mean(),
                "pressure_msl_lag1": pr1,
                "pressure_msl_diff_1d": pr1 - pr2,
                "pressure_msl_diff_3d": pr1 - pr4,
                "doy_sin": np.sin(2.0 * np.pi * day_of_year / 365.25),
                "doy_cos": np.cos(2.0 * np.pi * day_of_year / 365.25),
                "month_sin": np.sin(2.0 * np.pi * month / 12.0),
                "month_cos": np.cos(2.0 * np.pi * month / 12.0),
                "latitude": g["latitude"].astype(float),
                "longitude": g["longitude"].astype(float),
                "elevation_m": g["elevation_m"].astype(float),
            }
        )
        engineered_parts.append(feat)

    result = pd.concat(engineered_parts, ignore_index=True)

    # Drop rows with missing target or missing warm-up lag rows.
    essential = [TARGET_COLUMN, "precip_roll7_sum", "pressure_msl_diff_3d"]
    result = result.dropna(subset=essential).reset_index(drop=True)
    result = result.sort_values(["city_name", "date"]).reset_index(drop=True)
    return result


def chronological_split_by_city(
    features_df: pd.DataFrame,
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each city's time series chronologically without shuffling.

    The earliest ``1 - test_fraction`` rows form the training set and the most
    recent ``test_fraction`` rows form the held-out test set so zero future
    observations leak into training or preprocessing.
    """
    if not (0.05 <= test_fraction <= 0.45):
        raise ValueError("test_fraction must be between 0.05 and 0.45.")

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in features_df.groupby("city_name", sort=True):
        g = group.sort_values("date").reset_index(drop=True)
        split_idx = int(len(g) * (1.0 - test_fraction))
        if split_idx < 30 or len(g) - split_idx < 30:
            raise ValueError("Insufficient rows for a chronological train/test split.")
        train_parts.append(g.iloc[:split_idx])
        test_parts.append(g.iloc[split_idx:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    # Explicit leakage safeguard: every city's max train date < min test date.
    for city_name in train_df["city_name"].unique():
        max_train = train_df.loc[train_df["city_name"] == city_name, "date"].max()
        min_test = test_df.loc[test_df["city_name"] == city_name, "date"].min()
        if max_train >= min_test:
            raise RuntimeError(
                f"Chronological leakage detected for {city_name}: "
                f"train max {max_train} >= test min {min_test}"
            )

    return train_df, test_df
