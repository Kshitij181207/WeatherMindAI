"""Open-Meteo weather API service module (pure Python, no Streamlit imports).

Provides real-time geocoding, current observations, hourly/daily forecasts,
and historical archive weather data from the official Open-Meteo APIs:
https://open-meteo.com/en/docs
"""

from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests

from src.config import (
    DATA_SOURCE_OPEN_METEO_ARCHIVE,
    DATA_SOURCE_OPEN_METEO_CURRENT,
    DATA_SOURCE_OPEN_METEO_FORECAST,
    DATA_SOURCE_OPEN_METEO_GLOFAS,
    OPEN_METEO_ARCHIVE_LAG_DAYS,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FLOOD_URL,
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_GEOCODING_URL,
    OPEN_METEO_TIMEOUT_SECONDS,
)

# Official WMO weather interpretation codes returned by Open-Meteo.
WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

_COMPASS_DIRECTIONS = (
    "N",
    "NNE",
    "NE",
    "ENE",
    "E",
    "ESE",
    "SE",
    "SSE",
    "S",
    "SSW",
    "SW",
    "WSW",
    "W",
    "WNW",
    "NW",
    "NNW",
)


class WeatherAPIError(Exception):
    """Raised when an Open-Meteo API request fails or returns invalid data."""


def decode_weather_code(code: int | float | None) -> str:
    """Convert an Open-Meteo WMO weather code to a readable condition label."""
    if code is None or pd.isna(code):
        return "Unknown"
    return WMO_WEATHER_CODES.get(int(code), f"Code {int(code)}")


def deg_to_compass(degrees: float | None) -> str:
    """Convert wind direction in degrees (0–360) to a 16-point compass label."""
    if degrees is None or pd.isna(degrees):
        return "N/A"
    idx = int((float(degrees) + 11.25) / 22.5) % 16
    return _COMPASS_DIRECTIONS[idx]


def get_default_historical_range(days: int = 30) -> tuple[date, date]:
    """Return a safe (start_date, end_date) respecting archive API delay."""
    end_date = date.today() - timedelta(days=OPEN_METEO_ARCHIVE_LAG_DAYS)
    start_date = end_date - timedelta(days=max(days - 1, 1))
    return start_date, end_date


def _get_json(
    url: str,
    params: dict[str, Any],
    timeout: int,
    allow_list: bool = False,
) -> dict[str, Any] | list[Any]:
    """Execute an HTTP GET request with timeout and structured error handling."""
    try:
        response = requests.get(url, params=params, timeout=timeout)
    except requests.exceptions.Timeout as exc:
        raise WeatherAPIError(
            f"Open-Meteo request timed out after {timeout}s. Please try again."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise WeatherAPIError(
            "Could not reach Open-Meteo. Check your internet connection and try again."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise WeatherAPIError(f"Network error contacting Open-Meteo: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise WeatherAPIError(
            f"Open-Meteo returned a non-JSON response (HTTP {response.status_code})."
        ) from exc

    if response.status_code != 200 or (isinstance(payload, dict) and payload.get("error")):
        reason = payload.get("reason") if isinstance(payload, dict) else None
        detail = reason or f"HTTP {response.status_code}"
        raise WeatherAPIError(f"Open-Meteo API error: {detail}")

    valid_types = (dict, list) if allow_list else (dict,)
    if not isinstance(payload, valid_types):
        raise WeatherAPIError("Open-Meteo returned an unexpected response format.")

    return payload


def _format_location_label(item: dict[str, Any]) -> str:
    """Format a geocoding result into a clear human-readable city label."""
    parts = [item.get("name", "Unknown")]
    admin1 = item.get("admin1")
    country = item.get("country")
    if admin1 and admin1 != item.get("name"):
        parts.append(admin1)
    if country:
        parts.append(country)
    return ", ".join(parts)


def geocode_city(
    city_name: str,
    count: int = 8,
    timeout: int = OPEN_METEO_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Convert a city name into geographical coordinates via Open-Meteo Geocoding."""
    query = city_name.strip()
    if len(query) < 2:
        raise WeatherAPIError("Please enter at least 2 characters for a city name.")

    payload = _get_json(
        OPEN_METEO_GEOCODING_URL,
        params={
            "name": query,
            "count": count,
            "language": "en",
            "format": "json",
        },
        timeout=timeout,
    )

    results = payload.get("results") or []
    locations: list[dict[str, Any]] = []
    for item in results:
        if "latitude" not in item or "longitude" not in item:
            continue
        locations.append(
            {
                "id": item.get("id"),
                "name": item.get("name", query),
                "admin1": item.get("admin1"),
                "country": item.get("country", "Unknown"),
                "country_code": item.get("country_code", ""),
                "latitude": float(item["latitude"]),
                "longitude": float(item["longitude"]),
                "elevation_m": item.get("elevation"),
                "timezone": item.get("timezone", "auto"),
                "population": item.get("population"),
                "display_label": _format_location_label(item),
            }
        )

    return locations


def fetch_current_and_forecast(
    latitude: float,
    longitude: float,
    forecast_days: int = 7,
    timeout: int = OPEN_METEO_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch real current weather plus hourly and daily forecasts from Open-Meteo."""
    if not (1 <= forecast_days <= 16):
        raise WeatherAPIError("forecast_days must be between 1 and 16.")

    payload = _get_json(
        OPEN_METEO_FORECAST_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "timezone": "auto",
            "forecast_days": forecast_days,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m,wind_direction_10m,"
                "surface_pressure"
            ),
            "hourly": (
                "temperature_2m,relative_humidity_2m,precipitation,"
                "precipitation_probability,wind_speed_10m,weather_code"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_sum,precipitation_probability_max,wind_speed_10m_max"
            ),
        },
        timeout=timeout,
    )

    raw_current = payload.get("current")
    raw_hourly = payload.get("hourly")
    raw_daily = payload.get("daily")
    if not raw_current or not raw_hourly or not raw_daily:
        raise WeatherAPIError(
            "Open-Meteo response was missing current, hourly, or daily forecast data."
        )

    current = {
        "time": raw_current.get("time"),
        "temperature_c": raw_current.get("temperature_2m"),
        "apparent_temperature_c": raw_current.get("apparent_temperature"),
        "humidity_pct": raw_current.get("relative_humidity_2m"),
        "precipitation_mm": raw_current.get("precipitation"),
        "wind_speed_kmh": raw_current.get("wind_speed_10m"),
        "wind_direction_deg": raw_current.get("wind_direction_10m"),
        "wind_compass": deg_to_compass(raw_current.get("wind_direction_10m")),
        "surface_pressure_hpa": raw_current.get("surface_pressure"),
        "weather_code": raw_current.get("weather_code"),
        "condition": decode_weather_code(raw_current.get("weather_code")),
        "data_source": DATA_SOURCE_OPEN_METEO_CURRENT,
    }

    hourly_df = pd.DataFrame(
        {
            "time": pd.to_datetime(raw_hourly.get("time", [])),
            "temperature_c": raw_hourly.get("temperature_2m", []),
            "humidity_pct": raw_hourly.get("relative_humidity_2m", []),
            "precipitation_mm": raw_hourly.get("precipitation", []),
            "precipitation_probability_pct": raw_hourly.get(
                "precipitation_probability", []
            ),
            "wind_speed_kmh": raw_hourly.get("wind_speed_10m", []),
            "weather_code": raw_hourly.get("weather_code", []),
        }
    )
    hourly_df["condition"] = hourly_df["weather_code"].apply(decode_weather_code)
    hourly_df["data_source"] = DATA_SOURCE_OPEN_METEO_FORECAST

    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw_daily.get("time", [])),
            "temp_max_c": raw_daily.get("temperature_2m_max", []),
            "temp_min_c": raw_daily.get("temperature_2m_min", []),
            "precipitation_sum_mm": raw_daily.get("precipitation_sum", []),
            "precipitation_probability_max_pct": raw_daily.get(
                "precipitation_probability_max", []
            ),
            "wind_speed_max_kmh": raw_daily.get("wind_speed_10m_max", []),
            "weather_code": raw_daily.get("weather_code", []),
        }
    )
    daily_df["condition"] = daily_df["weather_code"].apply(decode_weather_code)
    daily_df["data_source"] = DATA_SOURCE_OPEN_METEO_FORECAST

    metadata = {
        "latitude": payload.get("latitude", latitude),
        "longitude": payload.get("longitude", longitude),
        "elevation_m": payload.get("elevation"),
        "timezone": payload.get("timezone", "UTC"),
        "timezone_abbreviation": payload.get("timezone_abbreviation", ""),
        "data_source": DATA_SOURCE_OPEN_METEO_FORECAST,
    }

    return {
        "metadata": metadata,
        "current": current,
        "hourly": hourly_df,
        "daily": daily_df,
    }


def fetch_historical_weather(
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
    timeout: int = OPEN_METEO_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch real daily historical weather observations from Open-Meteo Archive."""
    if start_date > end_date:
        raise WeatherAPIError("Start date must be on or before end date.")

    max_archive_date = date.today() - timedelta(days=2)
    if end_date > max_archive_date:
        raise WeatherAPIError(
            f"Historical archive data lags slightly behind today. "
            f"Please pick an end date on or before {max_archive_date.isoformat()}."
        )

    payload = _get_json(
        OPEN_METEO_ARCHIVE_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "timezone": "auto",
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "temperature_2m_mean,precipitation_sum,wind_speed_10m_max,"
                "relative_humidity_2m_mean,pressure_msl_mean,surface_pressure_mean"
            ),
        },
        timeout=timeout,
    )

    raw_daily = payload.get("daily")
    if not raw_daily or not raw_daily.get("time"):
        raise WeatherAPIError(
            "Open-Meteo returned no historical records for the selected date range."
        )

    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw_daily.get("time", [])),
            "temp_max_c": raw_daily.get("temperature_2m_max", []),
            "temp_min_c": raw_daily.get("temperature_2m_min", []),
            "temp_mean_c": raw_daily.get("temperature_2m_mean", []),
            "humidity_mean_pct": raw_daily.get("relative_humidity_2m_mean", []),
            "precipitation_sum_mm": raw_daily.get("precipitation_sum", []),
            "wind_speed_max_kmh": raw_daily.get("wind_speed_10m_max", []),
            "pressure_msl_mean_hpa": raw_daily.get("pressure_msl_mean", []),
            "surface_pressure_mean_hpa": raw_daily.get("surface_pressure_mean", []),
            "weather_code": raw_daily.get("weather_code", []),
        }
    )
    daily_df["condition"] = daily_df["weather_code"].apply(decode_weather_code)
    daily_df["data_source"] = DATA_SOURCE_OPEN_METEO_ARCHIVE

    metadata = {
        "latitude": payload.get("latitude", latitude),
        "longitude": payload.get("longitude", longitude),
        "elevation_m": payload.get("elevation"),
        "timezone": payload.get("timezone", "UTC"),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "data_source": DATA_SOURCE_OPEN_METEO_ARCHIVE,
    }

    return {
        "metadata": metadata,
        "daily": daily_df,
    }


def fetch_current_weather_batch(
    locations: list[dict[str, Any]],
    timeout: int = OPEN_METEO_TIMEOUT_SECONDS,
) -> pd.DataFrame:
    """Fetch real current weather for multiple locations in one Open-Meteo call.

    Reuses the official Open-Meteo Forecast API by passing comma-separated
    coordinates. Each row preserves its geocoded display metadata and is
    explicitly tagged ``OPEN_METEO_CURRENT``.
    """
    if not locations:
        return pd.DataFrame()

    lat_param = ",".join(f"{float(loc['latitude']):.4f}" for loc in locations)
    lon_param = ",".join(f"{float(loc['longitude']):.4f}" for loc in locations)

    payload = _get_json(
        OPEN_METEO_FORECAST_URL,
        params={
            "latitude": lat_param,
            "longitude": lon_param,
            "timezone": "auto",
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m,wind_direction_10m,"
                "surface_pressure"
            ),
        },
        timeout=timeout,
        allow_list=True,
    )

    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(locations):
        raise WeatherAPIError(
            "Open-Meteo returned an unexpected number of batch weather records."
        )

    rows: list[dict[str, Any]] = []
    for loc, item in zip(locations, items):
        raw_current = item.get("current") or {}
        wind_deg = raw_current.get("wind_direction_10m")
        rows.append(
            {
                "name": loc["name"],
                "country": loc.get("country", "Unknown"),
                "display_label": loc["display_label"],
                "latitude": float(loc["latitude"]),
                "longitude": float(loc["longitude"]),
                "elevation_m": item.get("elevation", loc.get("elevation_m")),
                "timezone": item.get("timezone", loc.get("timezone", "UTC")),
                "timezone_abbreviation": item.get("timezone_abbreviation", ""),
                "time": raw_current.get("time"),
                "temperature_c": raw_current.get("temperature_2m"),
                "apparent_temperature_c": raw_current.get("apparent_temperature"),
                "humidity_pct": raw_current.get("relative_humidity_2m"),
                "precipitation_mm": raw_current.get("precipitation"),
                "wind_speed_kmh": raw_current.get("wind_speed_10m"),
                "wind_direction_deg": wind_deg,
                "wind_compass": deg_to_compass(wind_deg),
                "surface_pressure_hpa": raw_current.get("surface_pressure"),
                "weather_code": raw_current.get("weather_code"),
                "condition": decode_weather_code(raw_current.get("weather_code")),
                "data_source": DATA_SOURCE_OPEN_METEO_CURRENT,
            }
        )

    return pd.DataFrame(rows)


def fetch_glofas_discharge(
    latitude: float,
    longitude: float,
    past_days: int = 14,
    forecast_days: int = 7,
    timeout: int = OPEN_METEO_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch coarse (~5 km) GloFAS v4 modeled river discharge from Open-Meteo Flood API.

    Clearly labelled ``OPEN_METEO_GLOFAS_MODELED`` — this is a gridded model
    estimate, NOT a local river gauge observation.
    """
    payload = _get_json(
        OPEN_METEO_FLOOD_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "daily": "river_discharge,river_discharge_mean,river_discharge_max",
            "past_days": past_days,
            "forecast_days": forecast_days,
        },
        timeout=timeout,
    )

    raw_daily = payload.get("daily")
    if not raw_daily or not raw_daily.get("time"):
        raise WeatherAPIError("Open-Meteo Flood API returned no discharge data.")

    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw_daily.get("time", [])),
            "river_discharge_m3s": raw_daily.get("river_discharge", []),
            "river_discharge_mean_m3s": raw_daily.get("river_discharge_mean", []),
            "river_discharge_max_m3s": raw_daily.get("river_discharge_max", []),
        }
    )
    daily_df["data_source"] = DATA_SOURCE_OPEN_METEO_GLOFAS

    # Split recent modeled baseline vs upcoming forecast window.
    today = pd.Timestamp.today().normalize()
    recent = daily_df[daily_df["date"] < today]["river_discharge_m3s"].dropna()
    upcoming = daily_df[daily_df["date"] >= today]["river_discharge_max_m3s"].dropna()
    if upcoming.empty:
        upcoming = daily_df[daily_df["date"] >= today]["river_discharge_m3s"].dropna()

    baseline_mean = float(recent.mean()) if not recent.empty else None
    forecast_max = float(upcoming.max()) if not upcoming.empty else None
    # Only compute relative ratio when baseline represents an active channel (>1 m3/s).
    ratio = (
        round(forecast_max / baseline_mean, 2)
        if (baseline_mean is not None and forecast_max is not None and baseline_mean > 1.0)
        else None
    )

    return {
        "metadata": {
            "latitude": payload.get("latitude", latitude),
            "longitude": payload.get("longitude", longitude),
            "elevation_m": payload.get("elevation"),
            "timezone": payload.get("timezone", "UTC"),
            "data_source": DATA_SOURCE_OPEN_METEO_GLOFAS,
            "is_observed_gauge": False,
            "note": (
                "GloFAS v4 modeled river discharge (~5 km global grid). "
                "Grid cell may not align with the main river channel and is NOT a local gauge."
            ),
        },
        "daily": daily_df,
        "summary": {
            "baseline_mean_m3s": round(baseline_mean, 2) if baseline_mean is not None else None,
            "forecast_max_m3s": round(forecast_max, 2) if forecast_max is not None else None,
            "relative_discharge_ratio": ratio,
            "channel_active": bool(baseline_mean is not None and baseline_mean > 1.0),
        },
    }
