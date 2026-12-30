"""End-to-end integration, caching, sensitivity, and edge-case pytest suite."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.early_warning import generate_flood_alert
from src.flood_risk import assess_flood_risk, extract_rainfall_metrics
from src.hydrology import compute_dem_hydrology_from_geotiff
from src.ml_rainfall import load_rainfall_artifacts, predict_next_day_rainfall
from src.terrain import (
    DEMDataError,
    analyze_region_terrain,
    bbox_from_center_radius,
    download_dem_tile,
    format_tile_name,
)
from src.weather_api import fetch_current_weather_batch


def test_empty_datasets_and_missing_values() -> None:
    # Empty location batch returns empty DataFrame without making an API call.
    with patch("src.weather_api.requests.get") as mock_get:
        out = fetch_current_weather_batch([])
        assert out.empty
        mock_get.assert_not_called()

    # Empty hourly DataFrame must return None metrics, never 0.0.
    empty_weather = {"current": {"precipitation_mm": None, "time": None}, "hourly": pd.DataFrame()}
    metrics = extract_rainfall_metrics(empty_weather)
    assert metrics["current_precip_mm"] is None
    assert metrics["peak_hourly_mm"] is None
    assert metrics["accum_24h_mm"] is None
    assert metrics["accum_48h_mm"] is None
    assert metrics["accum_72h_mm"] is None

    # Assessing with zero available components raises ValueError explicitly.
    with pytest.raises(ValueError, match="no valid data components"):
        assess_flood_risk(
            location={"display_label": "Nowhere", "latitude": 0.0, "longitude": 0.0},
            weather_bundle=empty_weather,
            terrain_result=None,
            hydro_result=None,
        )


def test_corrupted_model_file_raises_cleanly(tmp_path: Path) -> None:
    bad_model = tmp_path / "model.joblib"
    bad_meta = tmp_path / "meta.json"
    bad_preds = tmp_path / "preds.csv"
    bad_model.write_bytes(b"corrupted joblib bytes")
    bad_meta.write_text("{}", encoding="utf-8")
    bad_preds.write_text("date,target_precip_mm\n", encoding="utf-8")

    with pytest.raises(Exception):
        load_rainfall_artifacts(bad_model, bad_meta, bad_preds)


def test_dem_tile_cache_avoids_redownload(tmp_path: Path) -> None:
    tile_name = format_tile_name(51, -1)
    cached_path = tmp_path / f"{tile_name}.tif"
    cached_path.write_bytes(b"dummy-cached-content")

    with patch("src.terrain.requests.get") as mock_get:
        returned = download_dem_tile(tile_name, cache_dir=tmp_path)
        assert returned == cached_path
        mock_get.assert_not_called()


def test_flood_risk_monotonic_rainfall_sensitivity() -> None:
    loc = {"display_label": "SensitivityTest", "latitude": 25.0, "longitude": 75.0}
    terr = {
        "elevation_summary": {"mean_m": 50.0},
        "slope_summary": {"mean_deg": 1.5},
        "slope_classes": pd.DataFrame([{"slope_class": "Flat (0–2°)", "area_pct": 70.0}]),
    }
    hydro = {
        "summary": {
            "twi_p90": 11.0,
            "high_accumulation_pct": 10.0,
            "depression_pct": 10.0,
            "low_lying_pct": 30.0,
        }
    }

    scores = []
    for hourly_rate in (0.0, 0.5, 2.0, 5.0, 12.0, 25.0):
        weather = {
            "current": {"precipitation_mm": hourly_rate, "time": "2026-12-30T12:00"},
            "hourly": pd.DataFrame({"precipitation_mm": [hourly_rate] * 72}),
        }
        res = assess_flood_risk(loc, weather, terr, hydro)
        scores.append(res["overall_score"])

    # Higher rainfall must never lower the flood-risk score.
    assert all(scores[i] <= scores[i + 1] for i in range(len(scores) - 1))
    assert scores[0] < scores[-1]
    assert 0.0 <= scores[0] and scores[-1] <= 100.0


def test_end_to_end_pipeline_with_cached_london_dem() -> None:
    raw_dem_tile = Path("data/raw/dem/Copernicus_DSM_COG_30_N51_00_W001_00_DEM.tif")
    if not raw_dem_tile.exists():
        pytest.skip("London DEM tile not cached locally.")

    loc = {
        "display_label": "London, England, United Kingdom",
        "name": "London",
        "latitude": 51.51,
        "longitude": -0.13,
        "elevation_m": 25.0,
    }

    # 1. ML rainfall inference using real cached archive tail.
    model, meta, _ = load_rainfall_artifacts()
    raw = pd.read_csv("data/raw/open_meteo_training_raw.csv", parse_dates=["date"])
    london_hist = raw[raw["city_name"] == "London"].sort_values("date").tail(14)
    est = predict_next_day_rainfall(model, london_hist, loc, "London")
    assert est["predicted_precip_mm"] >= 0.0

    # 2. Cached DEM terrain + projected slope (no network call!).
    bbox = bbox_from_center_radius(loc["latitude"], loc["longitude"], 8)
    with patch("src.terrain.requests.get") as mock_get:
        terr = analyze_region_terrain(bbox, center_lat=loc["latitude"], center_lon=loc["longitude"], region_label=loc["display_label"])
        mock_get.assert_not_called()

    # 3. Hydrological proxies from clipped GeoTIFF.
    hydro = compute_dem_hydrology_from_geotiff(terr["elevation_tif_path"], loc["latitude"], loc["longitude"])
    assert hydro["projected_crs"] == terr["projected_crs"]
    assert np.isfinite(hydro["susceptibility_grid"]).any()

    # 4. Flood-risk assessment + early warning alert.
    weather = {
        "current": {"precipitation_mm": 1.0, "time": "2026-12-30T12:00"},
        "hourly": pd.DataFrame({"precipitation_mm": [0.5] * 72}),
    }
    assessment = assess_flood_risk(loc, weather, terr, hydro, ml_estimate_mm=est["predicted_precip_mm"])
    alert = generate_flood_alert(assessment)

    assert assessment["latitude"] == loc["latitude"]
    assert assessment["longitude"] == loc["longitude"]
    assert 0.0 <= assessment["overall_score"] <= 100.0
    assert abs(sum(assessment["effective_weights"].values()) - 1.0) < 1e-3
    assert alert["is_official_warning"] is False
    assert alert["assessed_at_utc"] == assessment["assessed_at_utc"]
    assert len(meta["trained_cities"]) == 8


def test_invalid_coordinates_rejected() -> None:
    with pytest.raises(DEMDataError):
        bbox_from_center_radius(95.0, 0.0, 10)
    with pytest.raises(DEMDataError):
        bbox_from_center_radius(0.0, 190.0, 10)
    with pytest.raises(DEMDataError):
        bbox_from_center_radius(10.0, 10.0, -5)
