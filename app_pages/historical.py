"""Historical weather analysis powered by Open-Meteo Archive API."""

from datetime import date, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from components.metrics import (
    format_temperature,
    format_value,
    render_location_caption,
)
from src.charts import (
    build_historical_precip_wind_chart,
    build_historical_temperature_chart,
)
from src.config import DEFAULT_HISTORICAL_DAYS, OPEN_METEO_ARCHIVE_LAG_DAYS
from src.data_loader import celsius_to_fahrenheit
from src.weather_api import (
    WeatherAPIError,
    fetch_historical_weather,
    get_default_historical_range,
)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_historical(
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
) -> dict[str, Any]:
    """Cache Open-Meteo archive responses for 30 minutes."""
    return fetch_historical_weather(
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
    )


location: dict[str, Any] | None = st.session_state.get("selected_location")
temp_unit: str = st.session_state["temp_unit"]

if not location:
    st.info(
        "Use the sidebar **Search city worldwide** box to choose a location.",
        title="No city selected",
        icon=":material/search:",
    )
    st.stop()

default_start, default_end = get_default_historical_range(DEFAULT_HISTORICAL_DAYS)
max_end = date.today() - timedelta(days=2)

st.badge("Historical archive · Open-Meteo", icon=":material/history:", color="violet")
st.caption(
    f"Past daily observations from the Open-Meteo Historical Weather Archive API "
    f"(note: archive data typically lags {OPEN_METEO_ARCHIVE_LAG_DAYS} days behind today). "
    "Never mixed with live forecasts or synthetic sample data."
)

preset_map = {"14 days": 14, "30 days": 30, "90 days": 90}
preset = st.segmented_control(
    "Quick range",
    options=[*preset_map.keys(), "Custom"],
    default="30 days",
    key="historical_range_preset",
)

if preset in preset_map:
    start_date, end_date = get_default_historical_range(preset_map[preset])
else:
    date_selection = st.date_input(
        "Select historical date range",
        value=(default_start, default_end),
        max_value=max_end,
        key="historical_custom_dates",
        help="Choose a start and end date for past observations.",
    )
    if not isinstance(date_selection, tuple) or len(date_selection) != 2:
        st.info("Please select both a start date and an end date.", icon=":material/info:")
        st.stop()
    start_date, end_date = date_selection

with st.spinner(
    f"Fetching Open-Meteo archive data for {location['display_label']} "
    f"({start_date} to {end_date})..."
):
    try:
        archive = _cached_historical(
            latitude=location["latitude"],
            longitude=location["longitude"],
            start_date=start_date,
            end_date=end_date,
        )
    except WeatherAPIError as exc:
        st.error(
            str(exc),
            title="Could not load historical weather data",
            icon=":material/error:",
        )
        st.stop()

meta = archive["metadata"]
hist_df: pd.DataFrame = archive["daily"]
city_label = location["display_label"]

render_location_caption(location, meta)
st.caption(f"Archive window: **{meta['start_date']}** to **{meta['end_date']}** ({len(hist_df)} days)")

# KPIs computed directly from real archive records.
with st.container(horizontal=True):
    st.metric(
        "Avg mean temp",
        value=format_temperature(hist_df["temp_mean_c"].mean(), temp_unit),
        border=True,
    )
    st.metric(
        "Peak high",
        value=format_temperature(hist_df["temp_max_c"].max(), temp_unit),
        border=True,
    )
    st.metric(
        "Lowest low",
        value=format_temperature(hist_df["temp_min_c"].min(), temp_unit),
        border=True,
    )
    st.metric(
        "Total precipitation",
        value=format_value(hist_df["precipitation_sum_mm"].sum(), " mm", decimals=1),
        border=True,
    )
    st.metric(
        "Avg humidity",
        value=format_value(hist_df["humidity_mean_pct"].mean(), "%", decimals=0),
        border=True,
    )
    st.metric(
        "Peak wind",
        value=format_value(hist_df["wind_speed_max_kmh"].max(), " km/h", decimals=1),
        border=True,
    )

st.plotly_chart(
    build_historical_temperature_chart(hist_df, temp_unit, city_label),
    width="stretch",
    theme="streamlit",
    alt=f"Historical daily temperature trends for {city_label}",
)
st.plotly_chart(
    build_historical_precip_wind_chart(hist_df, city_label),
    width="stretch",
    theme="streamlit",
    alt=f"Historical daily precipitation and peak wind speed for {city_label}",
)

st.subheader("Historical daily records", anchor=False)
display_df = hist_df.copy()
if temp_unit == "°F":
    display_df["min_display"] = display_df["temp_min_c"].apply(celsius_to_fahrenheit).round(1)
    display_df["mean_display"] = display_df["temp_mean_c"].apply(celsius_to_fahrenheit).round(1)
    display_df["max_display"] = display_df["temp_max_c"].apply(celsius_to_fahrenheit).round(1)
else:
    display_df["min_display"] = display_df["temp_min_c"].round(1)
    display_df["mean_display"] = display_df["temp_mean_c"].round(1)
    display_df["max_display"] = display_df["temp_max_c"].round(1)

st.dataframe(
    display_df[
        [
            "date",
            "min_display",
            "mean_display",
            "max_display",
            "humidity_mean_pct",
            "precipitation_sum_mm",
            "wind_speed_max_kmh",
            "condition",
            "data_source",
        ]
    ],
    alt=f"Historical daily weather observations table for {city_label}",
    hide_index=True,
    width="stretch",
    column_config={
        "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
        "min_display": st.column_config.NumberColumn(f"Min ({temp_unit})", format="%.1f"),
        "mean_display": st.column_config.NumberColumn(f"Mean ({temp_unit})", format="%.1f"),
        "max_display": st.column_config.NumberColumn(f"Max ({temp_unit})", format="%.1f"),
        "humidity_mean_pct": st.column_config.NumberColumn("Avg humidity (%)", format="%d%%"),
        "precipitation_sum_mm": st.column_config.NumberColumn("Precip sum (mm)", format="%.1f"),
        "wind_speed_max_kmh": st.column_config.NumberColumn("Max wind (km/h)", format="%.1f"),
        "condition": "Condition",
        "data_source": "Source",
    },
)

csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
safe_city = location["name"].lower().replace(" ", "_")
st.download_button(
    "Download historical data (CSV)",
    data=csv_bytes,
    file_name=f"{safe_city}_open_meteo_{meta['start_date']}_to_{meta['end_date']}.csv",
    mime="text/csv",
    icon=":material/download:",
    width="content",
)
