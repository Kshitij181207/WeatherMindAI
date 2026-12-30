"""Pytest suite for data loading, preprocessing, ML artifacts, and API failures."""

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import requests

from src.data_loader import celsius_to_fahrenheit, load_sample_weather
from src.ml_rainfall import (
    compute_regression_metrics,
    load_rainfall_artifacts,
    predict_next_day_rainfall,
)
from src.preprocessing import (
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    audit_raw_weather_data,
    build_rainfall_features,
    chronological_split_by_city,
)
from src.terrain import DEMDataError, analyze_region_terrain, validate_bbox
from src.weather_api import (
    WeatherAPIError,
    decode_weather_code,
    deg_to_compass,
    fetch_historical_weather,
    geocode_city,
)


def _make_synthetic_archive_df(days: int = 90) -> pd.DataFrame:
    """Controlled test fixture strictly for unit testing logic (never for training)."""
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "city_name": "TestCity",
            "display_label": "TestCity, Testland",
            "latitude": 10.0,
            "longitude": 20.0,
            "elevation_m": 100.0,
            "temp_max_c": np.linspace(25, 32, days),
            "temp_min_c": np.linspace(15, 22, days),
            "temp_mean_c": np.linspace(20, 27, days),
            "humidity_mean_pct": np.linspace(50, 80, days),
            "precipitation_sum_mm": np.linspace(0, 10, days),
            "wind_speed_max_kmh": np.linspace(5, 20, days),
            "pressure_msl_mean_hpa": np.linspace(1015, 1005, days),
            "data_source": "TEST_FIXTURE",
        }
    )


def test_sample_loader_and_unit_conversion(tmp_path: Path) -> None:
    df = load_sample_weather()
    assert len(df) == 12
    assert set(df["data_source"].unique()) == {"SYNTHETIC_SAMPLE"}
    assert abs(celsius_to_fahrenheit(0.0) - 32.0) < 1e-6
    assert abs(celsius_to_fahrenheit(100.0) - 212.0) < 1e-6

    with pytest.raises(FileNotFoundError):
        load_sample_weather(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("city,temp_c\nLondon,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_sample_weather(bad_csv)


def test_audit_and_zero_leakage_features() -> None:
    raw = _make_synthetic_archive_df(100)
    # Inject a duplicate to confirm audit catches it.
    raw_dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    audit = audit_raw_weather_data(raw_dup)
    assert audit["duplicate_city_date_rows"] == 1

    # Perturb the last day's target and weather values -> its lag features MUST NOT change.
    base_feat = build_rainfall_features(raw)
    perturbed = raw.copy()
    perturbed.loc[perturbed.index[-1], ["precipitation_sum_mm", "temp_mean_c", "humidity_mean_pct", "pressure_msl_mean_hpa"]] = [999.0, -50.0, 100.0, 950.0]
    pert_feat = build_rainfall_features(perturbed)

    last_base = base_feat.iloc[-1]
    last_pert = pert_feat.iloc[-1]
    for col in NUMERIC_FEATURES:
        assert np.isclose(last_base[col], last_pert[col]), f"Leakage detected in feature {col}!"
    assert last_pert[TARGET_COLUMN] == 999.0


def test_chronological_split_strict_ordering() -> None:
    raw = _make_synthetic_archive_df(200)
    feats = build_rainfall_features(raw)
    train_df, test_df = chronological_split_by_city(feats, test_fraction=0.2)
    assert len(train_df) + len(test_df) == len(feats)
    assert train_df["date"].max() < test_df["date"].min()

    # Too-small dataset must raise ValueError cleanly.
    small = build_rainfall_features(_make_synthetic_archive_df(60))
    with pytest.raises(ValueError, match="Insufficient rows"):
        chronological_split_by_city(small, test_fraction=0.2)


def test_regression_metrics_clips_negatives() -> None:
    m = compute_regression_metrics([0.0, 5.0, 10.0], [-4.0, 5.0, 10.0])
    assert m["mae"] == 0.0
    assert m["rmse"] == 0.0
    assert m["r2"] == 1.0


def test_missing_model_artifacts_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_rainfall_model"):
        load_rainfall_artifacts(
            model_path=tmp_path / "m.joblib",
            metadata_path=tmp_path / "meta.json",
            preds_path=tmp_path / "preds.csv",
        )


def test_saved_model_inference_and_artifact_integrity() -> None:
    model, meta, preds = load_rainfall_artifacts()
    assert meta["synthetic_data_used"] is False
    assert meta["train_date_range"]["end"] < meta["test_date_range"]["start"]
    assert len(preds) == meta["test_rows"]

    hist = _make_synthetic_archive_df(14)
    est = predict_next_day_rainfall(
        model=model,
        recent_history_df=hist,
        location={"display_label": "Delhi", "latitude": 28.6, "longitude": 77.2, "elevation_m": 231.0},
        city_name_for_model="Delhi",
    )
    assert est["predicted_precip_mm"] >= 0.0


def test_weather_api_helpers_and_failure_paths() -> None:
    assert decode_weather_code(0) == "Clear sky"
    assert decode_weather_code(None) == "Unknown"
    assert deg_to_compass(0) == "N"
    assert deg_to_compass(None) == "N/A"

    with pytest.raises(WeatherAPIError, match="at least 2 characters"):
        geocode_city("a")

    with pytest.raises(WeatherAPIError, match="Start date"):
        fetch_historical_weather(51.5, -0.1, date.today(), date.today() - timedelta(days=3))

    with patch("src.weather_api.requests.get", side_effect=requests.exceptions.Timeout):
        with pytest.raises(WeatherAPIError, match="timed out"):
            geocode_city("London")

    with patch("src.weather_api.requests.get", side_effect=requests.exceptions.ConnectionError):
        with pytest.raises(WeatherAPIError, match="Could not reach Open-Meteo"):
            geocode_city("London")

    bad_json_resp = Mock(status_code=500)
    bad_json_resp.json.side_effect = ValueError("not json")
    with patch("src.weather_api.requests.get", return_value=bad_json_resp):
        with pytest.raises(WeatherAPIError, match="non-JSON"):
            geocode_city("London")

    api_err_resp = Mock(status_code=429)
    api_err_resp.json.return_value = {"error": True, "reason": "Rate limit exceeded"}
    with patch("src.weather_api.requests.get", return_value=api_err_resp):
        with pytest.raises(WeatherAPIError, match="Rate limit exceeded"):
            geocode_city("London")


def test_corrupted_dem_tile_is_handled_and_cleared(tmp_path: Path) -> None:
    # Create a fake corrupted cached GeoTIFF for London's tile.
    tile_name = "Copernicus_DSM_COG_30_N51_00_W001_00_DEM"
    corrupt_file = tmp_path / f"{tile_name}.tif"
    corrupt_file.write_bytes(b"NOT_A_VALID_GEOTIFF")

    with pytest.raises(DEMDataError, match="corrupted"):
        analyze_region_terrain(
            bbox=(-0.15, 51.48, -0.05, 51.55),
            raw_cache_dir=tmp_path,
            processed_dir=tmp_path / "proc",
        )
    assert not corrupt_file.exists(), "Corrupted cached tile should be removed."

    with pytest.raises(DEMDataError, match="Invalid longitude"):
        validate_bbox((10.0, 10.0, 5.0, 12.0))
