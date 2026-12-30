"""Explainable, physics-informed weighted flood-risk assessment engine.

Combines real rainfall observations/forecasts, Copernicus DEM GLO-90 terrain
metrics, DEM-derived hydrological proxies (+ optional GloFAS modeled discharge),
and optional user-supplied exposure inputs into a transparent 0–100 score.

IMPORTANT: This score is a preliminary susceptibility/risk index — it is NOT a
validated probability of flooding and NOT an official emergency warning.
"""

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    FLOOD_DEFAULT_WEIGHTS,
    FLOOD_NORMALIZATION_THRESHOLDS,
    FLOOD_RISK_TIERS,
)


def normalize_linear(value: float | None, low: float, high: float) -> float | None:
    """Linearly normalize a value from [low, high] into [0.0, 1.0].

    Returns ``None`` when ``value`` is missing or NaN (never substitutes zero).
    """
    if value is None or pd.isna(value):
        return None
    if high <= low:
        raise ValueError(f"Normalization upper bound ({high}) must exceed lower bound ({low}).")
    return float(np.clip((float(value) - low) / (high - low), 0.0, 1.0))


def _weighted_mean_available(items: list[tuple[str, float | None, float]]) -> tuple[float | None, dict[str, float]]:
    """Compute weighted mean across only non-missing sub-indicators."""
    available = [(name, val, w) for name, val, w in items if val is not None]
    if not available:
        return None, {}
    total_w = sum(w for _, _, w in available)
    if total_w <= 0:
        return None, {}
    score = sum(val * (w / total_w) for _, val, w in available)
    breakdown = {name: round(val, 3) for name, val, _ in available}
    return round(float(np.clip(score, 0.0, 1.0)), 4), breakdown


def classify_risk_score(
    score_0_100: float,
    tiers: tuple[tuple[str, float, float, str], ...] = FLOOD_RISK_TIERS,
) -> tuple[str, str]:
    """Map a 0–100 risk score to (classification_label, badge_color)."""
    s = float(np.clip(score_0_100, 0.0, 100.0))
    for label, low, high, color in tiers:
        if s <= high:
            return label, color
    return tiers[-1][0], tiers[-1][3]


def extract_rainfall_metrics(weather_bundle: dict[str, Any] | None) -> dict[str, float | None]:
    """Extract real precipitation metrics from an Open-Meteo current+forecast bundle.

    Missing values remain ``None`` and are never coerced to 0.0.
    """
    if not weather_bundle:
        return {
            "current_precip_mm": None,
            "peak_hourly_mm": None,
            "accum_24h_mm": None,
            "accum_48h_mm": None,
            "accum_72h_mm": None,
            "observed_time": None,
        }

    current = weather_bundle.get("current") or {}
    hourly_df: pd.DataFrame | None = weather_bundle.get("hourly")

    cur_p = current.get("precipitation_mm")
    cur_p_val = float(cur_p) if cur_p is not None and not pd.isna(cur_p) else None

    def _window_sum(df: pd.DataFrame | None, hours: int) -> float | None:
        if df is None or df.empty or "precipitation_mm" not in df.columns:
            return None
        slice_s = df["precipitation_mm"].head(hours)
        if slice_s.empty or slice_s.isna().all():
            return None
        # Only sum when at least 75% of expected window hours are present.
        if slice_s.notna().sum() < max(int(hours * 0.75), 1):
            return None
        return round(float(slice_s.dropna().sum()), 2)

    peak_72h: float | None = None
    if hourly_df is not None and not hourly_df.empty and "precipitation_mm" in hourly_df.columns:
        s72 = hourly_df["precipitation_mm"].head(72).dropna()
        if not s72.empty:
            peak_72h = round(float(s72.max()), 2)

    return {
        "current_precip_mm": round(cur_p_val, 2) if cur_p_val is not None else None,
        "peak_hourly_mm": peak_72h,
        "accum_24h_mm": _window_sum(hourly_df, 24),
        "accum_48h_mm": _window_sum(hourly_df, 48),
        "accum_72h_mm": _window_sum(hourly_df, 72),
        "observed_time": current.get("time"),
    }


def score_rainfall_risk(
    rain_metrics: dict[str, Any],
    thresholds: dict[str, tuple[float, float]] = FLOOD_NORMALIZATION_THRESHOLDS,
) -> dict[str, Any]:
    """Compute normalized [0, 1] rainfall risk avoiding double-counting.

    Uses orthogonal emphasis: short-term intensity (current + peak hourly)
    and multi-day accumulation (24h, 48h, 72h).
    """
    n_cur = normalize_linear(rain_metrics.get("current_precip_mm"), *thresholds["current_precip_mm"])
    n_peak = normalize_linear(rain_metrics.get("peak_hourly_mm"), *thresholds["peak_hourly_mm"])
    n_24 = normalize_linear(rain_metrics.get("accum_24h_mm"), *thresholds["accum_24h_mm"])
    n_48 = normalize_linear(rain_metrics.get("accum_48h_mm"), *thresholds["accum_48h_mm"])
    n_72 = normalize_linear(rain_metrics.get("accum_72h_mm"), *thresholds["accum_72h_mm"])

    score, breakdown = _weighted_mean_available(
        [
            ("current_precip", n_cur, 0.15),
            ("peak_hourly_72h", n_peak, 0.25),
            ("accum_24h", n_24, 0.25),
            ("accum_48h", n_48, 0.20),
            ("accum_72h", n_72, 0.15),
        ]
    )
    missing = [
        k
        for k, v in (
            ("current_precip_mm", n_cur),
            ("peak_hourly_mm", n_peak),
            ("accum_24h_mm", n_24),
            ("accum_48h_mm", n_48),
            ("accum_72h_mm", n_72),
        )
        if v is None
    ]
    return {
        "score": score,
        "available": score is not None,
        "sub_scores": breakdown,
        "missing_indicators": missing,
    }


def score_terrain_risk(
    terrain_result: dict[str, Any] | None,
    hydro_summary: dict[str, Any] | None,
    thresholds: dict[str, tuple[float, float]] = FLOOD_NORMALIZATION_THRESHOLDS,
) -> dict[str, Any]:
    """Compute normalized [0, 1] terrain vulnerability from Copernicus DEM stats."""
    if not terrain_result:
        return {
            "score": None,
            "available": False,
            "sub_scores": {},
            "missing_indicators": ["dem_terrain"],
        }

    slope_df: pd.DataFrame = terrain_result["slope_classes"]
    flat_row = slope_df[slope_df["slope_class"].str.startswith("Flat")]
    flat_pct = float(flat_row["area_pct"].iloc[0]) if not flat_row.empty else None

    low_lying_pct = (hydro_summary or {}).get("low_lying_pct")
    depression_pct = (hydro_summary or {}).get("depression_pct")

    n_flat = normalize_linear(flat_pct, *thresholds["flat_slope_pct"])
    n_low = normalize_linear(low_lying_pct, *thresholds["low_lying_pct"])
    n_dep = normalize_linear(depression_pct, *thresholds["depression_pct"])

    score, breakdown = _weighted_mean_available(
        [
            ("flat_slope_share", n_flat, 0.35),
            ("low_lying_share", n_low, 0.35),
            ("local_depression_share", n_dep, 0.30),
        ]
    )
    missing = [
        k
        for k, v in (
            ("flat_slope_pct", n_flat),
            ("low_lying_pct", n_low),
            ("depression_pct", n_dep),
        )
        if v is None
    ]
    return {
        "score": score,
        "available": score is not None,
        "sub_scores": breakdown,
        "missing_indicators": missing,
    }


def score_hydrology_risk(
    hydro_summary: dict[str, Any] | None,
    glofas_summary: dict[str, Any] | None,
    thresholds: dict[str, tuple[float, float]] = FLOOD_NORMALIZATION_THRESHOLDS,
) -> dict[str, Any]:
    """Compute normalized [0, 1] hydrological proxy risk.

    Clearly distinguishes DEM-derived proxies from GloFAS modeled river discharge.
    """
    twi_p90 = (hydro_summary or {}).get("twi_p90")
    high_acc_pct = (hydro_summary or {}).get("high_accumulation_pct")
    glofas_ratio = (glofas_summary or {}).get("relative_discharge_ratio")

    n_twi = normalize_linear(twi_p90, *thresholds["twi_p90"])
    n_acc = normalize_linear(high_acc_pct, *thresholds["high_accum_pct"])
    n_glofas = normalize_linear(glofas_ratio, *thresholds["glofas_ratio"])

    score, breakdown = _weighted_mean_available(
        [
            ("twi_p90_proxy", n_twi, 0.40),
            ("flow_accumulation_proxy", n_acc, 0.35),
            ("glofas_discharge_ratio", n_glofas, 0.25),
        ]
    )
    missing = []
    if n_twi is None:
        missing.append("twi_p90_proxy")
    if n_acc is None:
        missing.append("flow_accumulation_proxy")
    if n_glofas is None:
        missing.append("glofas_discharge_ratio (inactive or unavailable)")

    return {
        "score": score,
        "available": score is not None,
        "sub_scores": breakdown,
        "missing_indicators": missing,
    }


def assess_flood_risk(
    location: dict[str, Any],
    weather_bundle: dict[str, Any] | None,
    terrain_result: dict[str, Any] | None,
    hydro_result: dict[str, Any] | None,
    glofas_bundle: dict[str, Any] | None = None,
    manual_exposure_score: float | None = None,
    weights: dict[str, float] | None = None,
    ml_estimate_mm: float | None = None,
    tiers: tuple[tuple[str, float, float, str], ...] = FLOOD_RISK_TIERS,
) -> dict[str, Any]:
    """Compute an explainable weighted flood-risk assessment (0–100)."""
    base_weights = dict(weights or FLOOD_DEFAULT_WEIGHTS)
    rain_metrics = extract_rainfall_metrics(weather_bundle)
    hydro_summary = hydro_result.get("summary") if hydro_result else None
    glofas_summary = glofas_bundle.get("summary") if glofas_bundle else None

    rainfall_comp = score_rainfall_risk(rain_metrics)
    terrain_comp = score_terrain_risk(terrain_result, hydro_summary)
    hydrology_comp = score_hydrology_risk(hydro_summary, glofas_summary)

    # Exposure is disabled (None) unless the user supplies an explicit scenario value.
    exp_score = (
        float(np.clip(manual_exposure_score, 0.0, 1.0))
        if manual_exposure_score is not None
        else None
    )
    exposure_comp = {
        "score": exp_score,
        "available": exp_score is not None,
        "sub_scores": {"user_scenario_exposure": round(exp_score, 3)} if exp_score is not None else {},
        "missing_indicators": [] if exp_score is not None else ["exposure_dataset_unavailable"],
    }

    components = {
        "rainfall": rainfall_comp,
        "terrain": terrain_comp,
        "hydrology": hydrology_comp,
        "exposure": exposure_comp,
    }

    # Transparently redistribute weights across only available pillars.
    active_raw_sum = sum(
        max(float(base_weights.get(k, 0.0)), 0.0)
        for k, comp in components.items()
        if comp["available"]
    )
    if active_raw_sum <= 0:
        raise ValueError("Cannot compute flood risk: no valid data components are available.")

    effective_weights: dict[str, float] = {}
    contributions: dict[str, float] = {}
    redistributed_from: list[str] = []

    for key, comp in components.items():
        if comp["available"] and max(float(base_weights.get(key, 0.0)), 0.0) > 0:
            eff_w = max(float(base_weights[key]), 0.0) / active_raw_sum
            effective_weights[key] = round(eff_w, 4)
            contributions[key] = round(comp["score"] * eff_w * 100.0, 2)
        else:
            effective_weights[key] = 0.0
            contributions[key] = 0.0
            if max(float(base_weights.get(key, 0.0)), 0.0) > 0:
                redistributed_from.append(key)

    overall_score = round(float(np.clip(sum(contributions.values()), 0.0, 100.0)), 1)
    risk_label, risk_color = classify_risk_score(overall_score, tiers=tiers)

    # Human-readable explanation of why this location received its score.
    reasons: list[str] = []
    if rainfall_comp["available"]:
        a24 = rain_metrics.get("accum_24h_mm")
        a72 = rain_metrics.get("accum_72h_mm")
        r_txt = f"Rainfall component scored {rainfall_comp['score'] * 100:.0f}/100"
        if a24 is not None and a72 is not None:
            r_txt += f" (forecast {a24:.1f} mm / 24h, {a72:.1f} mm / 72h)."
        else:
            r_txt += " based on available precipitation fields."
        reasons.append(r_txt)
    if terrain_comp["available"] and terrain_result:
        reasons.append(
            f"Terrain vulnerability scored {terrain_comp['score'] * 100:.0f}/100 "
            f"(mean elev {terrain_result['elevation_summary']['mean_m']:.0f} m, "
            f"mean slope {terrain_result['slope_summary']['mean_deg']:.1f}°)."
        )
    if hydrology_comp["available"] and hydro_summary:
        reasons.append(
            f"Hydrological proxy scored {hydrology_comp['score'] * 100:.0f}/100 "
            f"(TWI p90 = {hydro_summary['twi_p90']:.1f}, "
            f"high flow-accum = {hydro_summary['high_accumulation_pct']:.1f}%)."
        )
    if redistributed_from:
        reasons.append(
            f"Unavailable component(s) ({', '.join(redistributed_from)}) were excluded "
            "and their weights redistributed proportionally across active components."
        )

    # Rank active components by contribution points to identify primary drivers.
    ranked_drivers = sorted(
        [(k, v) for k, v in contributions.items() if effective_weights[k] > 0],
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "location_label": location["display_label"],
        "latitude": float(location["latitude"]),
        "longitude": float(location["longitude"]),
        "assessed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall_score": overall_score,
        "risk_label": risk_label,
        "risk_color": risk_color,
        "is_flood_probability": False,
        "base_weights": base_weights,
        "effective_weights": effective_weights,
        "redistributed_from": redistributed_from,
        "components": components,
        "contributions_points": contributions,
        "ranked_drivers": ranked_drivers,
        "rainfall_metrics": rain_metrics,
        "ml_estimate_mm": ml_estimate_mm,
        "glofas_summary": glofas_summary,
        "explanations": reasons,
    }
