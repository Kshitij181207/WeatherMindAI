"""Shared sidebar controls, global city search, and application info."""

from typing import Any

import streamlit as st

from src.config import (
    APP_EDITION,
    APP_NAME,
    APP_VERSION,
    DEFAULT_CITY_QUERY,
    SUPPORTED_TEMP_UNITS,
)
from src.weather_api import WeatherAPIError, geocode_city


@st.cache_data(ttl=86400, show_spinner=False)
def _cached_geocode(city_name: str) -> list[dict[str, Any]]:
    """Cache Open-Meteo geocoding results for 24 hours."""
    return geocode_city(city_name)


def _ensure_default_city() -> None:
    """Populate initial city search results once per session using real geocoding."""
    if st.session_state["location_results"]:
        return
    try:
        matches = _cached_geocode(DEFAULT_CITY_QUERY)
    except WeatherAPIError as exc:
        st.session_state["location_error"] = str(exc)
        return
    if matches:
        st.session_state["location_results"] = matches
        st.session_state["selected_location"] = matches[0]
        st.session_state["location_error"] = None


def render_sidebar() -> None:
    """Render shared branding, city search, unit toggle, and app metadata."""
    _ensure_default_city()

    with st.sidebar:
        st.markdown(f"### :material/public: {APP_NAME}")
        st.caption(f"{APP_EDITION} · v{APP_VERSION.split(' ')[0]}")

        with st.form("city_search_form", border=False):
            city_query = st.text_input(
                "Search location",
                value=st.session_state["city_query"],
                placeholder="City worldwide (e.g. Tokyo)",
                key="sidebar_city_input",
                help="Uses Open-Meteo Geocoding API to find real coordinates.",
            )
            submitted = st.form_submit_button(
                "Search",
                icon=":material/search:",
                width="stretch",
                type="primary",
            )

        if submitted:
            st.session_state["city_query"] = city_query
            with st.spinner("Searching..."):
                try:
                    matches = _cached_geocode(city_query)
                except WeatherAPIError as exc:
                    st.session_state["location_error"] = str(exc)
                else:
                    if not matches:
                        st.session_state["location_error"] = (
                            f"No matching locations found for '{city_query.strip()}'."
                        )
                    else:
                        st.session_state["location_results"] = matches
                        st.session_state["selected_location"] = matches[0]
                        st.session_state["location_error"] = None
                        st.session_state["sidebar_location_index"] = 0

        if st.session_state["location_error"]:
            st.error(
                st.session_state["location_error"],
                title="Lookup failed",
                icon=":material/error:",
            )

        results: list[dict[str, Any]] = st.session_state["location_results"]
        if results:
            labels = [
                f"{item['display_label']} ({item['latitude']:.2f}, {item['longitude']:.2f})"
                for item in results
            ]
            current_index = st.session_state.get("sidebar_location_index", 0)
            if current_index >= len(labels):
                current_index = 0
            chosen_index = st.selectbox(
                "Active location",
                options=list(range(len(labels))),
                index=current_index,
                format_func=lambda idx: labels[idx],
                key="sidebar_location_index",
                help="Pick the exact city when multiple places share the same name.",
            )
            st.session_state["selected_location"] = results[chosen_index]

        selected_unit = st.segmented_control(
            "Temperature unit",
            options=list(SUPPORTED_TEMP_UNITS),
            default=st.session_state["temp_unit"],
            key="sidebar_temp_unit",
            help="Switch temperature display between Celsius and Fahrenheit.",
        )
        if selected_unit is not None:
            st.session_state["temp_unit"] = selected_unit

        with st.popover("About platform", icon=":material/info:", width="stretch"):
            st.markdown(
                f"**{APP_NAME} — {APP_EDITION}** (`v{APP_VERSION}`)\n\n"
                "- **Weather:** Open-Meteo Forecast, Archive & Flood APIs\n"
                "- **Terrain:** Copernicus DEM GLO-90 (~90 m DSM, ESA)\n"
                "- **Rainfall ML:** Ridge Regression (8 cities, experimental)\n"
                "- **Flood index:** Preliminary weighted susceptibility score\n\n"
                "Step 1 synthetic data is strictly isolated on its own tab. "
                "Alerts are unofficial and distinct from IMD / government warnings."
            )
