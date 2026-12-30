"""Unit tests for WeatherMind AI flood-risk engine, missing data & early warnings."""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.early_warning import generate_flood_alert
from src.flood_risk import (
    assess_flood_risk,
    classify_risk_score,
    extract_rainfall_metrics,
    normalize_linear,
    score_rainfall_risk,
)


def run_tests() -> None:
    # 1. Normalization bounds and missing-value preservation.
    assert normalize_linear(None, 0.0, 50.0) is None
    assert normalize_linear(float("nan"), 0.0, 50.0) is None
    assert normalize_linear(-5.0, 0.0, 50.0) == 0.0
    assert normalize_linear(100.0, 0.0, 50.0) == 1.0
    assert abs(normalize_linear(25.0, 0.0, 50.0) - 0.5) < 1e-6

    # 2. Missing rainfall must NOT become zero.
    empty_metrics = extract_rainfall_metrics(None)
    assert all(empty_metrics[k] is None for k in ("current_precip_mm", "accum_24h_mm", "accum_48h_mm", "accum_72h_mm"))
    empty_rain = score_rainfall_risk(empty_metrics)
    assert not empty_rain["available"] and empty_rain["score"] is None

    # 3. Classification thresholds.
    assert classify_risk_score(0.0)[0] == "Low Risk"
    assert classify_risk_score(20.0)[0] == "Low Risk"
    assert classify_risk_score(25.0)[0] == "Moderate Risk"
    assert classify_risk_score(50.0)[0] == "High Risk"
    assert classify_risk_score(70.0)[0] == "Very High Risk"
    assert classify_risk_score(95.0)[0] == "Critical Risk"

    # 4. Transparent weight redistribution when Exposure & Terrain are unavailable.
    loc = {"display_label": "Testville", "latitude": 10.0, "longitude": 20.0}
    hourly_df = pd.DataFrame({"precipitation_mm": [2.0] * 72})
    weather = {"current": {"precipitation_mm": 3.0, "time": "2026-12-30T10:00"}, "hourly": hourly_df}
    res = assess_flood_risk(
        location=loc,
        weather_bundle=weather,
        terrain_result=None,
        hydro_result=None,
        glofas_bundle=None,
        manual_exposure_score=None,
    )
    assert 0.0 <= res["overall_score"] <= 100.0
    assert res["effective_weights"]["rainfall"] == 1.0
    assert set(res["redistributed_from"]) == {"terrain", "hydrology", "exposure"}
    assert not res["is_flood_probability"]

    # 5. Early warning alert generation.
    alert = generate_flood_alert(res)
    assert not alert["is_official_warning"]
    assert alert["risk_score"] == res["overall_score"]
    assert alert["recommended_actions"]

    # 6. Heavy storm + vulnerable terrain produces higher score than dry scenario.
    heavy_hourly = pd.DataFrame({"precipitation_mm": [8.0] * 72})
    heavy_weather = {"current": {"precipitation_mm": 12.0, "time": "2026-12-30T10:00"}, "hourly": heavy_hourly}
    vuln_terrain = {
        "elevation_summary": {"mean_m": 15.0},
        "slope_summary": {"mean_deg": 1.0},
        "slope_classes": pd.DataFrame([{"slope_class": "Flat (0–2°)", "area_pct": 85.0}]),
    }
    vuln_hydro = {
        "summary": {"twi_p90": 13.5, "high_accumulation_pct": 18.0, "depression_pct": 25.0, "low_lying_pct": 55.0}
    }
    high_res = assess_flood_risk(
        location=loc,
        weather_bundle=heavy_weather,
        terrain_result=vuln_terrain,
        hydro_result=vuln_hydro,
        manual_exposure_score=0.8,
    )
    assert 60.0 <= high_res["overall_score"] <= 100.0
    assert high_res["overall_score"] > res["overall_score"]

    # 7. Active weights sum to 1.0.
    assert abs(sum(high_res["effective_weights"].values()) - 1.0) < 1e-3

    # 8. Dry flat terrain must NOT emit a misleading Moderate/High active alert.
    dry_weather = {"current": {"precipitation_mm": 0.0, "time": "2026-12-30T10:00"}, "hourly": pd.DataFrame({"precipitation_mm": [0.0] * 72})}
    dry_res = assess_flood_risk(
        location=loc,
        weather_bundle=dry_weather,
        terrain_result=vuln_terrain,
        hydro_result=vuln_hydro,
        manual_exposure_score=None,
    )
    dry_alert = generate_flood_alert(dry_res)
    assert dry_alert["risk_label"] == "Low Risk"
    assert dry_alert["trigger_note"] is not None

    print("ALL_FLOOD_RISK_UNIT_TESTS_PASSED")


def test_flood_risk_core_functions() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
