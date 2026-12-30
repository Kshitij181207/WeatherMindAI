"""Reproducible training and evaluation script for WeatherMind AI rainfall models.

Usage (from project root):
    .\\.venv\\Scripts\\python.exe scripts/train_rainfall_model.py
    .\\.venv\\Scripts\\python.exe scripts/train_rainfall_model.py --skip-fetch
"""

import argparse
import sys
import time
from pathlib import Path

# Allow running directly as `python scripts/train_rainfall_model.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import (
    ML_FEATURES_DATASET_PATH,
    ML_RAW_DATASET_PATH,
    ML_TRAINING_CITIES,
    ML_TRAINING_YEARS,
)
from src.ml_rainfall import save_training_artifacts, train_and_evaluate_models
from src.preprocessing import (
    audit_raw_weather_data,
    build_rainfall_features,
    chronological_split_by_city,
)
from src.weather_api import (
    WeatherAPIError,
    fetch_historical_weather,
    geocode_city,
    get_default_historical_range,
)


def _fetch_with_rate_limit_retry(
    fetch_fn,
    label: str,
    max_attempts: int = 3,
    wait_seconds: int = 65,
):
    """Retry Open-Meteo calls gracefully when a minutely rate limit is hit."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fetch_fn()
        except WeatherAPIError as exc:
            is_rate_limit = "limit exceeded" in str(exc).lower()
            if is_rate_limit and attempt < max_attempts:
                print(
                    f"  [RATE LIMIT] {label}: {exc} "
                    f"Waiting {wait_seconds}s before retry {attempt + 1}/{max_attempts}..."
                )
                time.sleep(wait_seconds)
                continue
            raise


def collect_training_data(years: int = ML_TRAINING_YEARS) -> pd.DataFrame:
    """Fetch multi-year real Open-Meteo Archive observations for training cities.

    Caches each city CSV under ``data/raw/cities/`` so interrupted runs resume
    without wasting API quota.
    """
    start_date, end_date = get_default_historical_range(days=years * 365)
    print(f"Fetching Open-Meteo Archive data from {start_date} to {end_date} ({years} years)...")

    city_cache_dir = ML_RAW_DATASET_PATH.parent / "cities"
    city_cache_dir.mkdir(parents=True, exist_ok=True)

    all_parts: list[pd.DataFrame] = []
    for idx, city_query in enumerate(ML_TRAINING_CITIES):
        cache_file = city_cache_dir / f"{city_query.lower().replace(' ', '_')}_{start_date}_{end_date}.csv"
        if cache_file.exists():
            df = pd.read_csv(cache_file, parse_dates=["date"])
            all_parts.append(df)
            print(f"  [CACHE] {df['display_label'].iloc[0]}: {len(df)} rows")
            continue

        if idx > 0:
            time.sleep(3)

        try:
            matches = _fetch_with_rate_limit_retry(
                lambda q=city_query: geocode_city(q, count=1),
                label=f"geocode:{city_query}",
            )
            if not matches:
                raise WeatherAPIError(f"Geocoding returned no results for '{city_query}'.")
            loc = matches[0]
            archive = _fetch_with_rate_limit_retry(
                lambda l=loc: fetch_historical_weather(
                    latitude=l["latitude"],
                    longitude=l["longitude"],
                    start_date=start_date,
                    end_date=end_date,
                    timeout=30,
                ),
                label=f"archive:{city_query}",
            )
        except WeatherAPIError as exc:
            raise RuntimeError(f"Failed fetching data for {city_query}: {exc}") from exc

        df = archive["daily"].copy()
        df["city_name"] = loc["name"]
        df["display_label"] = loc["display_label"]
        df["latitude"] = archive["metadata"]["latitude"]
        df["longitude"] = archive["metadata"]["longitude"]
        df["elevation_m"] = archive["metadata"]["elevation_m"]
        df.to_csv(cache_file, index=False)
        all_parts.append(df)
        print(
            f"  [OK] {loc['display_label']}: {len(df)} rows "
            f"(elev={archive['metadata']['elevation_m']} m)"
        )

    raw_df = pd.concat(all_parts, ignore_index=True)
    ML_RAW_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(ML_RAW_DATASET_PATH, index=False)
    print(f"Saved raw dataset: {ML_RAW_DATASET_PATH} ({len(raw_df)} rows)")
    return raw_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate WeatherMind AI rainfall regression models."
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Reuse existing data/raw/open_meteo_training_raw.csv instead of downloading.",
    )
    args = parser.parse_args()

    if args.skip_fetch and ML_RAW_DATASET_PATH.exists():
        print(f"Loading cached raw dataset: {ML_RAW_DATASET_PATH}")
        raw_df = pd.read_csv(ML_RAW_DATASET_PATH, parse_dates=["date"])
    else:
        raw_df = collect_training_data(years=ML_TRAINING_YEARS)

    print("\n--- Data Quality Audit ---")
    audit = audit_raw_weather_data(raw_df)
    print(
        f"Total rows: {audit['total_rows']} | Cities: {audit['city_count']} | "
        f"Range: {audit['start_date']} to {audit['end_date']}"
    )
    print(
        f"Duplicates: {audit['duplicate_city_date_rows']} | "
        f"Neg precip: {audit['negative_precip_rows']} | "
        f"Neg wind: {audit['negative_wind_rows']} | "
        f"Invalid humidity: {audit['invalid_humidity_rows']}"
    )
    print(f"Missing by column: {audit['missing_by_column']}")

    print("\n--- Feature Engineering & Chronological Split ---")
    features_df = build_rainfall_features(raw_df)
    ML_FEATURES_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(ML_FEATURES_DATASET_PATH, index=False)
    train_df, test_df = chronological_split_by_city(features_df, test_fraction=0.2)
    print(
        f"Feature rows: {len(features_df)} | Train: {len(train_df)} "
        f"({train_df['date'].min().date()} -> {train_df['date'].max().date()}) | "
        f"Test: {len(test_df)} "
        f"({test_df['date'].min().date()} -> {test_df['date'].max().date()})"
    )

    print("\n--- Training & Evaluation ---")
    best_model, metadata, test_preds = train_and_evaluate_models(
        train_df=train_df,
        test_df=test_df,
        audit_report=audit,
    )
    save_training_artifacts(best_model, metadata, test_preds)

    print("\nOverall Model Comparison (held-out chronological test set):")
    print(f"{'Model':34} | {'MAE (mm)':>8} | {'RMSE (mm)':>9} | {'R²':>7}")
    print("-" * 68)
    for row in metadata["model_comparison"]:
        marker = " *" if row["model"] == metadata["selected_model"] else ""
        print(
            f"{row['model']:34} | {row['mae']:8.3f} | {row['rmse']:9.3f} | {row['r2']:7.3f}{marker}"
        )

    print("\nPer-City Test Breakdown (selected model vs. Persistence baseline):")
    print(f"{'City':14} | {'MAE':>6} | {'RMSE':>6} | {'Base RMSE':>9} | {'R²':>6} | Beats Base")
    print("-" * 66)
    for city_name, m in metadata["per_city_test_metrics"].items():
        print(
            f"{city_name:14} | {m['model_mae']:6.2f} | {m['model_rmse']:6.2f} | "
            f"{m['persistence_rmse']:9.2f} | {m['model_r2']:6.3f} | {m['beats_persistence']}"
        )

    print("\nTop 8 Features (permutation importance, RMSE gain when shuffled):")
    for item in metadata["feature_importances"][:8]:
        print(f"  {item['feature']:24} +{item['importance_mean']:.4f} (+/- {item['importance_std']:.4f})")

    print("\nSaved artifacts to models/ successfully.")


if __name__ == "__main__":
    main()
