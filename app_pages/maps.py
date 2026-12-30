"""Interactive global weather map powered by Plotly and Open-Meteo."""

from typing import Any

import pandas as pd
import streamlit as st

from components.metrics import format_temperature, format_value
from src.charts import build_global_weather_map
from src.config import DEFAULT_MAP_CITY_QUERIES, MAP_REGION_VIEWS
from src.data_loader import celsius_to_fahrenheit
from src.weather_api import (
    WeatherAPIError,
    fetch_current_weather_batch,
    geocode_city,
)


@st.cache_data(ttl=86400, show_spinner=False)
def _cached_geocode(city_name: str) -> list[dict[str, Any]]:
    """Cache Open-Meteo geocoding lookups for 24 hours."""
    return geocode_city(city_name)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_batch_weather(locations_key: tuple[tuple[str, float, float], ...], locations: list[dict[str, Any]]) -> pd.DataFrame:
    """Cache batch Open-Meteo current weather responses for 10 minutes."""
    return fetch_current_weather_batch(locations)


def _location_dedupe_key(loc: dict[str, Any]) -> tuple[str, float, float]:
    return (
        loc["display_label"].lower(),
        round(float(loc["latitude"]), 2),
        round(float(loc["longitude"]), 2),
    )


def _initialize_starter_pins() -> None:
    """Resolve starter global city names via live Open-Meteo Geocoding once."""
    if st.session_state["map_locations"]:
        return
    resolved: list[dict[str, Any]] = []
    seen: set[tuple[str, float, float]] = set()
    for city_name in DEFAULT_MAP_CITY_QUERIES:
        try:
            matches = _cached_geocode(city_name)
        except WeatherAPIError:
            continue
        if matches:
            top = matches[0]
            key = _location_dedupe_key(top)
            if key not in seen:
                seen.add(key)
                resolved.append(top)
    st.session_state["map_locations"] = resolved


def _add_location_to_map(loc: dict[str, Any]) -> bool:
    """Add a geocoded location to the map watchlist if not already pinned."""
    existing_keys = {_location_dedupe_key(item) for item in st.session_state["map_locations"]}
    if _location_dedupe_key(loc) in existing_keys:
        return False
    st.session_state["map_locations"].append(loc)
    return True


temp_unit: str = st.session_state["temp_unit"]
sidebar_location: dict[str, Any] | None = st.session_state.get("selected_location")

if not st.session_state["map_locations"]:
    with st.spinner("Resolving global starter locations via Open-Meteo Geocoding..."):
        _initialize_starter_pins()

# Always include the sidebar's selected city on the map without duplicates.
combined_locations: list[dict[str, Any]] = list(st.session_state["map_locations"])
if sidebar_location is not None:
    existing_keys = {_location_dedupe_key(item) for item in combined_locations}
    if _location_dedupe_key(sidebar_location) not in existing_keys:
        combined_locations.append(sidebar_location)

st.badge("Live map · Open-Meteo current observations", icon=":material/public:", color="green")
st.caption(
    "Search any city worldwide in the sidebar or add pins below. Click any map "
    "marker to inspect its real-time weather details."
)

# --- Minimalist map controls bar ---
with st.container(horizontal=True, vertical_alignment="bottom"):
    layer = st.segmented_control(
        "Weather layer",
        options=["Temperature", "Precipitation", "Wind speed"],
        default="Temperature",
        key="map_weather_layer",
    )
    active_layer = layer or "Temperature"
    region_view = st.selectbox(
        "Region view",
        options=list(MAP_REGION_VIEWS),
        index=0,
        key="map_region_view",
        help="Quickly zoom to a continent or stay on the full world map.",
    )
    proj_choice = st.segmented_control(
        "Projection",
        options=["Flat", "Globe"],
        default="Flat",
        key="map_projection",
        help="Use Globe (orthographic) on the World view to spin Earth interactively.",
    )
    projection = (
        "orthographic"
        if (proj_choice == "Globe" and region_view == "World")
        else "natural earth"
    )

# --- Manage pins (add/remove any city worldwide) ---
with st.expander("Manage map locations", icon=":material/add_location:"):
    with st.form("map_add_city_form", border=False):
        add_col1, add_col2 = st.columns([3, 1], vertical_alignment="bottom")
        with add_col1:
            new_city = st.text_input(
                "Add city worldwide",
                placeholder="e.g. Reykjavik, Buenos Aires, Bangkok, Anchorage",
                key="map_add_city_input",
            )
        with add_col2:
            add_clicked = st.form_submit_button(
                "Add to map",
                icon=":material/add:",
                width="stretch",
            )

    if add_clicked:
        with st.spinner(f"Geocoding '{new_city}'..."):
            try:
                matches = _cached_geocode(new_city)
            except WeatherAPIError as exc:
                st.error(str(exc), title="City lookup failed", icon=":material/error:")
            else:
                if not matches:
                    st.warning(
                        f"No matching locations found for '{new_city.strip()}'.",
                        icon=":material/warning:",
                    )
                else:
                    added = _add_location_to_map(matches[0])
                    st.session_state["map_selected_label"] = matches[0]["display_label"]
                    if added:
                        st.success(f"Added {matches[0]['display_label']} to the map.")
                    else:
                        st.info(f"{matches[0]['display_label']} is already pinned on the map.")
                    st.rerun()

    if st.session_state["map_locations"]:
        removable_labels = [loc["display_label"] for loc in st.session_state["map_locations"]]
        rem_col1, rem_col2 = st.columns([3, 1], vertical_alignment="bottom")
        with rem_col1:
            to_remove = st.multiselect(
                "Remove pinned cities",
                options=removable_labels,
                key="map_remove_select",
            )
        with rem_col2:
            if st.button("Remove selected", width="stretch", disabled=not to_remove):
                st.session_state["map_locations"] = [
                    loc
                    for loc in st.session_state["map_locations"]
                    if loc["display_label"] not in to_remove
                ]
                if st.session_state["map_selected_label"] in to_remove:
                    st.session_state["map_selected_label"] = None
                st.rerun()

if not combined_locations:
    st.info(
        "No locations are pinned yet. Add a city above or search one in the sidebar.",
        icon=":material/info:",
    )
    st.stop()

# --- Fetch real Open-Meteo current weather in one batch request ---
cache_key = tuple(_location_dedupe_key(loc) for loc in combined_locations)
with st.spinner(f"Fetching real Open-Meteo weather for {len(combined_locations)} locations..."):
    try:
        weather_df = _cached_batch_weather(cache_key, combined_locations)
    except WeatherAPIError as exc:
        st.error(
            str(exc),
            title="Could not load live map weather data",
            icon=":material/error:",
        )
        st.stop()

# Determine highlighted city (explicit map click > sidebar search > first row).
valid_labels = weather_df["display_label"].tolist()
selected_label = st.session_state.get("map_selected_label")
if selected_label not in valid_labels:
    if sidebar_location and sidebar_location["display_label"] in valid_labels:
        selected_label = sidebar_location["display_label"]
    else:
        selected_label = valid_labels[0]

if proj_choice == "Globe" and region_view != "World":
    st.caption("Showing flat projection for the selected continent view. Switch Region view to World for the 3D globe.")

fig = build_global_weather_map(
    weather_df=weather_df,
    layer=active_layer,
    temp_unit=temp_unit,
    region_view=region_view,
    projection=projection,
    selected_label=selected_label,
)

event = st.plotly_chart(
    fig,
    width="stretch",
    height=540,
    theme="streamlit",
    on_select="rerun",
    selection_mode="points",
    key="global_weather_map",
    config={"scrollZoom": True},
    alt=f"Interactive global weather map showing {active_layer} from Open-Meteo",
)

# Handle clicking a marker directly on the map.
points = event.selection.points if event and hasattr(event, "selection") else []
if points:
    clicked_custom = points[0].get("customdata")
    if clicked_custom in valid_labels and clicked_custom != st.session_state.get("map_selected_label"):
        st.session_state["map_selected_label"] = clicked_custom
        selected_label = clicked_custom
        # Sync clicked city into sidebar selection so Overview/Historical match.
        for loc in combined_locations:
            if loc["display_label"] == clicked_custom:
                st.session_state["selected_location"] = loc
                break

# --- Selected location weather details ---
selected_row = weather_df[weather_df["display_label"] == selected_label].iloc[0]
st.subheader(selected_row["display_label"], anchor=False)
elev_text = (
    f"{float(selected_row['elevation_m']):.0f} m"
    if pd.notna(selected_row["elevation_m"])
    else "N/A"
)
st.caption(
    f"Lat {float(selected_row['latitude']):.2f}, Lon {float(selected_row['longitude']):.2f} · "
    f"Elevation {elev_text} · Timezone {selected_row['timezone']} · "
    f"Observed {selected_row['time']} {selected_row['timezone_abbreviation']} · "
    f"Source: {selected_row['data_source']}"
)

with st.container(horizontal=True):
    st.metric(
        "Temperature",
        value=format_temperature(selected_row["temperature_c"], temp_unit),
        border=True,
    )
    st.metric(
        "Feels like",
        value=format_temperature(selected_row["apparent_temperature_c"], temp_unit),
        border=True,
    )
    st.metric(
        "Humidity",
        value=format_value(selected_row["humidity_pct"], "%", decimals=0),
        border=True,
    )
    st.metric(
        "Precipitation",
        value=format_value(selected_row["precipitation_mm"], " mm", decimals=1),
        border=True,
    )
    st.metric(
        "Wind speed",
        value=format_value(selected_row["wind_speed_kmh"], " km/h", decimals=1),
        border=True,
    )
    st.metric("Condition", value=selected_row["condition"], border=True)

# --- Compact comparison table of all mapped locations ---
st.subheader(f"Pinned locations ({len(weather_df)})", anchor=False)
table_df = weather_df.copy()
if temp_unit == "°F":
    table_df["temp_display"] = table_df["temperature_c"].apply(celsius_to_fahrenheit).round(1)
else:
    table_df["temp_display"] = table_df["temperature_c"].round(1)

st.dataframe(
    table_df[
        [
            "display_label",
            "temp_display",
            "humidity_pct",
            "precipitation_mm",
            "wind_speed_kmh",
            "wind_compass",
            "condition",
            "latitude",
            "longitude",
            "data_source",
        ]
    ],
    alt="Current Open-Meteo weather summary for all locations shown on the global map",
    hide_index=True,
    width="stretch",
    column_config={
        "display_label": "Location",
        "temp_display": st.column_config.NumberColumn(f"Temp ({temp_unit})", format="%.1f"),
        "humidity_pct": st.column_config.NumberColumn("Humidity (%)", format="%d%%"),
        "precipitation_mm": st.column_config.NumberColumn("Precip (mm)", format="%.1f"),
        "wind_speed_kmh": st.column_config.NumberColumn("Wind (km/h)", format="%.1f"),
        "wind_compass": "Dir",
        "condition": "Condition",
        "latitude": st.column_config.NumberColumn("Lat", format="%.2f"),
        "longitude": st.column_config.NumberColumn("Lon", format="%.2f"),
        "data_source": "Source",
    },
)
