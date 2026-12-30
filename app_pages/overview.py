"""Global overview centerpiece: live weather, rainfall intelligence,
flood-risk summary, embedded world map, forecasts, and isolated Step 1 sample.
"""

from typing import Any

import pandas as pd
import streamlit as st

from components.metrics import format_temperature, format_value
from src.charts import (
    build_daily_forecast_chart,
    build_global_weather_map,
    build_hourly_humidity_wind_chart,
    build_hourly_precipitation_chart,
    build_hourly_temperature_chart,
)
from src.config import DEFAULT_FORECAST_DAYS, SYNTHETIC_DATA_NOTICE
from src.data_loader import celsius_to_fahrenheit, load_sample_weather
from src.early_warning import generate_flood_alert
from src.flood_risk import assess_flood_risk, extract_rainfall_metrics
from src.weather_api import (
    WeatherAPIError,
    fetch_current_and_forecast,
    fetch_current_weather_batch,
)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_forecast(
    latitude: float,
    longitude: float,
    forecast_days: int,
) -> dict[str, Any]:
    """Cache Open-Meteo current and forecast responses for 10 minutes."""
    return fetch_current_and_forecast(
        latitude=latitude,
        longitude=longitude,
        forecast_days=forecast_days,
    )


@st.cache_data(ttl=600, show_spinner=False)
def _cached_mini_map_weather(
    cache_key: tuple[tuple[str, float, float], ...],
    locations: list[dict[str, Any]],
) -> pd.DataFrame:
    return fetch_current_weather_batch(locations)


@st.cache_data(show_spinner=False)
def _cached_sample_weather() -> pd.DataFrame:
    """Cache the preserved Step 1 synthetic test CSV separately."""
    return load_sample_weather()


location: dict[str, Any] | None = st.session_state.get("selected_location")
temp_unit: str = st.session_state["temp_unit"]

if not location:
    st.info(
        "Use the sidebar **Search location** box to choose any city worldwide.",
        title="No location selected",
        icon=":material/search:",
    )
    st.stop()

with st.spinner(f"Loading Open-Meteo intelligence for {location['display_label']}..."):
    try:
        weather = _cached_forecast(
            latitude=location["latitude"],
            longitude=location["longitude"],
            forecast_days=DEFAULT_FORECAST_DAYS,
        )
    except WeatherAPIError as exc:
        st.error(
            str(exc),
            title="Could not load Open-Meteo weather data",
            icon=":material/error:",
        )
        st.stop()

meta = weather["metadata"]
current = weather["current"]
hourly_df: pd.DataFrame = weather["hourly"]
daily_df: pd.DataFrame = weather["daily"]
city_label = location["display_label"]
rain_metrics = extract_rainfall_metrics(weather)

# Compute a lightweight rainfall-only flood-risk summary (terrain/hydrology live on /flood_risk).
quick_assessment = assess_flood_risk(
    location=location,
    weather_bundle=weather,
    terrain_result=None,
    hydro_result=None,
)
quick_alert = generate_flood_alert(quick_assessment)

st.caption(
    "Environmental intelligence platform combining live Open-Meteo observations, "
    "hourly/daily forecasts, Copernicus DEM terrain, and explainable flood-risk screening."
)

tab_current, tab_hourly, tab_daily, tab_sample = st.tabs(
    [
        "Overview & intelligence",
        "Hourly forecast",
        "Daily forecast",
        "Step 1 synthetic sample",
    ]
)

# --- Tab 1: Executive Overview & Intelligence Centerpiece ---
with tab_current:
    st.badge(
        f"Open-Meteo live · {current['time']} {meta['timezone_abbreviation']}",
        icon=":material/cloud:",
        color="green",
    )

    with st.container(horizontal=True):
        st.metric(
            "Temperature",
            value=format_temperature(current["temperature_c"], temp_unit),
            delta=f"Feels {format_temperature(current['apparent_temperature_c'], temp_unit)}",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        st.metric(
            "Humidity",
            value=format_value(current["humidity_pct"], "%", decimals=0),
            border=True,
        )
        st.metric(
            "Precipitation",
            value=format_value(current["precipitation_mm"], " mm", decimals=1),
            border=True,
        )
        st.metric(
            "Wind speed",
            value=format_value(current["wind_speed_kmh"], " km/h", decimals=1),
            delta=f"{current['wind_compass']} ({format_value(current['wind_direction_deg'], '°', decimals=0)})",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        st.metric(
            "Condition",
            value=current["condition"],
            delta=f"{format_value(current['surface_pressure_hpa'], ' hPa', decimals=0)}",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )

    # Intelligence summary cards: Rainfall & Flood-risk screening
    intel_left, intel_right = st.columns(2)
    with intel_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Rainfall intelligence", anchor=False, icon=":material/rainy:")
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.metric("Next 24 h", value=format_value(rain_metrics["accum_24h_mm"], " mm", 1))
            with rc2:
                st.metric("Next 48 h", value=format_value(rain_metrics["accum_48h_mm"], " mm", 1))
            with rc3:
                st.metric("Next 72 h", value=format_value(rain_metrics["accum_72h_mm"], " mm", 1))
            st.caption(
                f"Peak hourly intensity (72 h): **{format_value(rain_metrics['peak_hourly_mm'], ' mm/h', 2)}** · "
                "Open-Meteo forecast (`OPEN_METEO_FORECAST`)."
            )
            l1, l2 = st.columns(2)
            with l1:
                st.page_link("app_pages/forecast.py", label="AI rainfall forecast", icon=":material/rainy:")
            with l2:
                st.page_link("app_pages/historical.py", label="Historical archive", icon=":material/history:")

    with intel_right:
        with st.container(border=True, height="stretch"):
            st.subheader("Flood-risk screening", anchor=False, icon=":material/flood:")
            st.badge(
                f"{quick_alert['risk_label']} · {quick_assessment['overall_score']:.1f} / 100 (rainfall-only preview)",
                color=quick_alert["risk_color"],
            )
            st.markdown(f"**{quick_alert['headline']}**")
            st.caption(
                "Quick screening uses Open-Meteo rainfall only. Open **Flood-risk assessment** "
                "for full Copernicus DEM terrain, D8 hydrology, and GloFAS river discharge."
            )
            l3, l4 = st.columns(2)
            with l3:
                st.page_link("app_pages/flood_assessment.py", label="Full flood-risk assessment", icon=":material/flood:")
            with l4:
                st.page_link("app_pages/terrain_analysis.py", label="Terrain & elevation", icon=":material/landscape:")

    # Compact interactive map preview showing current global context
    preview_locs: list[dict[str, Any]] = list(st.session_state.get("map_locations") or [])
    if not any(item["display_label"] == location["display_label"] for item in preview_locs):
        preview_locs.append(location)
    if preview_locs:
        key = tuple(
            (item["display_label"], round(float(item["latitude"]), 2), round(float(item["longitude"]), 2))
            for item in preview_locs
        )
        try:
            map_df = _cached_mini_map_weather(key, preview_locs)
        except WeatherAPIError:
            st.caption("Global map preview temporarily unavailable.")
        else:
            fig_mini = build_global_weather_map(
                weather_df=map_df,
                layer="Temperature",
                temp_unit=temp_unit,
                region_view="World",
                projection="natural earth",
                selected_label=location["display_label"],
            )
            fig_mini.update_layout(height=360)
            st.plotly_chart(
                fig_mini,
                width="stretch",
                height=360,
                theme="streamlit",
                config={"scrollZoom": True},
                alt=f"Interactive world temperature map highlighting {city_label}",
            )
            st.page_link("app_pages/maps.py", label="Open full interactive global weather maps", icon=":material/map:")

    # Prominent 48 h temperature trend preview
    st.plotly_chart(
        build_hourly_temperature_chart(hourly_df.head(48), temp_unit, city_label),
        width="stretch",
        theme="streamlit",
        alt=f"Next 48 hours forecast temperature for {city_label}",
    )

# --- Tab 2: Hourly forecast (real Open-Meteo forecast) ---
with tab_hourly:
    st.badge(
        f"Hourly forecast · Open-Meteo ({DEFAULT_FORECAST_DAYS} days available)",
        icon=":material/schedule:",
        color="blue",
    )
    horizon_map = {"24 hours": 24, "48 hours": 48, "72 hours": 72, "7 days": 168}
    horizon_label = st.segmented_control(
        "Forecast horizon",
        options=list(horizon_map.keys()),
        default="48 hours",
        key="overview_hourly_horizon",
    )
    hours = horizon_map[horizon_label] if horizon_label else 48
    hourly_slice = hourly_df.head(hours)

    st.plotly_chart(
        build_hourly_temperature_chart(hourly_slice, temp_unit, city_label),
        width="stretch",
        theme="streamlit",
        alt=f"Hourly forecast temperature for {city_label} over the next {hours} hours",
    )
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            build_hourly_precipitation_chart(hourly_slice, city_label),
            width="stretch",
            theme="streamlit",
            alt=f"Hourly precipitation and rain probability forecast for {city_label}",
        )
    with col_right:
        st.plotly_chart(
            build_hourly_humidity_wind_chart(hourly_slice, city_label),
            width="stretch",
            theme="streamlit",
            alt=f"Hourly humidity and wind speed forecast for {city_label}",
        )

    with st.expander("View hourly forecast table"):
        hourly_table = hourly_slice.copy()
        temp_col = "temp_display"
        hourly_table[temp_col] = (
            hourly_table["temperature_c"].apply(celsius_to_fahrenheit).round(1)
            if temp_unit == "°F"
            else hourly_table["temperature_c"].round(1)
        )
        st.dataframe(
            hourly_table[
                [
                    "time",
                    temp_col,
                    "humidity_pct",
                    "precipitation_mm",
                    "precipitation_probability_pct",
                    "wind_speed_kmh",
                    "condition",
                    "data_source",
                ]
            ],
            alt=f"Hourly Open-Meteo weather forecast table for {city_label}",
            hide_index=True,
            width="stretch",
            column_config={
                "time": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
                temp_col: st.column_config.NumberColumn(f"Temp ({temp_unit})", format="%.1f"),
                "humidity_pct": st.column_config.NumberColumn("Humidity (%)", format="%d%%"),
                "precipitation_mm": st.column_config.NumberColumn("Precip (mm)", format="%.2f"),
                "precipitation_probability_pct": st.column_config.NumberColumn("Rain prob (%)", format="%d%%"),
                "wind_speed_kmh": st.column_config.NumberColumn("Wind (km/h)", format="%.1f"),
                "condition": "Condition",
                "data_source": "Source",
            },
        )

# --- Tab 3: Daily forecast (real Open-Meteo forecast) ---
with tab_daily:
    st.badge(
        f"{DEFAULT_FORECAST_DAYS}-day daily forecast · Open-Meteo",
        icon=":material/calendar_today:",
        color="blue",
    )
    st.plotly_chart(
        build_daily_forecast_chart(daily_df, temp_unit, city_label),
        width="stretch",
        theme="streamlit",
        alt=f"Daily minimum and maximum forecast temperature for {city_label}",
    )

    daily_table = daily_df.copy()
    if temp_unit == "°F":
        daily_table["max_display"] = daily_table["temp_max_c"].apply(celsius_to_fahrenheit).round(1)
        daily_table["min_display"] = daily_table["temp_min_c"].apply(celsius_to_fahrenheit).round(1)
    else:
        daily_table["max_display"] = daily_table["temp_max_c"].round(1)
        daily_table["min_display"] = daily_table["temp_min_c"].round(1)

    st.dataframe(
        daily_table[
            [
                "date",
                "min_display",
                "max_display",
                "precipitation_sum_mm",
                "precipitation_probability_max_pct",
                "wind_speed_max_kmh",
                "condition",
                "data_source",
            ]
        ],
        alt=f"Daily Open-Meteo forecast table for {city_label}",
        hide_index=True,
        width="stretch",
        column_config={
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "min_display": st.column_config.NumberColumn(f"Min ({temp_unit})", format="%.1f"),
            "max_display": st.column_config.NumberColumn(f"Max ({temp_unit})", format="%.1f"),
            "precipitation_sum_mm": st.column_config.NumberColumn("Precip sum (mm)", format="%.1f"),
            "precipitation_probability_max_pct": st.column_config.NumberColumn("Max rain prob (%)", format="%d%%"),
            "wind_speed_max_kmh": st.column_config.NumberColumn("Max wind (km/h)", format="%.1f"),
            "condition": "Condition",
            "data_source": "Source",
        },
    )

# --- Tab 4: Preserved Step 1 synthetic sample (strictly isolated) ---
with tab_sample:
    st.badge("Isolated Step 1 test data", icon=":material/science:", color="orange")
    st.warning(
        SYNTHETIC_DATA_NOTICE,
        title="Synthetic sample data only",
        icon=":material/science:",
    )
    try:
        sample_df = _cached_sample_weather()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc), title="Could not load sample dataset", icon=":material/error:")
    else:
        regions = sorted(sample_df["region"].unique().tolist())
        selected_regions = st.multiselect(
            "Filter synthetic sample by region",
            options=regions,
            default=regions,
            key="sample_region_filter",
        )
        filtered = (
            sample_df[sample_df["region"].isin(selected_regions)]
            if selected_regions
            else sample_df.iloc[0:0]
        )
        st.dataframe(
            filtered,
            alt="Isolated Step 1 synthetic sample weather dataset",
            hide_index=True,
            width="stretch",
        )
