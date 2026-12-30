"""Main entry point for WeatherMind AI — Global Edition."""

import streamlit as st

from components.metrics import render_top_bar
from components.sidebar import render_sidebar
from src.config import APP_EDITION, APP_NAME, DEFAULT_CITY_QUERY, DEFAULT_TEMP_UNIT

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_EDITION}",
    page_icon=":material/public:",
    layout="wide",
)

# Initialize shared per-session state in one predictable place.
if "temp_unit" not in st.session_state:
    st.session_state["temp_unit"] = DEFAULT_TEMP_UNIT
if "city_query" not in st.session_state:
    st.session_state["city_query"] = DEFAULT_CITY_QUERY
if "location_results" not in st.session_state:
    st.session_state["location_results"] = []
if "selected_location" not in st.session_state:
    st.session_state["selected_location"] = None
if "location_error" not in st.session_state:
    st.session_state["location_error"] = None
if "map_locations" not in st.session_state:
    st.session_state["map_locations"] = []
if "map_selected_label" not in st.session_state:
    st.session_state["map_selected_label"] = None

pages = {
    "Weather intelligence": [
        st.Page(
            "app_pages/overview.py",
            title="Global overview",
            icon=":material/public:",
            default=True,
            help=(
                "Real-time current weather plus hourly and daily forecasts from "
                "Open-Meteo for any searched city worldwide."
            ),
        ),
        st.Page(
            "app_pages/historical.py",
            title="Historical analysis",
            icon=":material/history:",
            help=(
                "Real daily historical weather observations from the Open-Meteo "
                "Archive API with interactive Plotly charts and CSV export."
            ),
        ),
        st.Page(
            "app_pages/maps.py",
            title="Global weather maps",
            icon=":material/map:",
            help=(
                "Interactive Plotly world map showing real Open-Meteo current "
                "temperature, precipitation, and wind layers worldwide."
            ),
        ),
        st.Page(
            "app_pages/forecast.py",
            title="Rainfall forecasting",
            icon=":material/rainy:",
            help=(
                "Scikit-learn rainfall amount regression trained on 5 years of "
                "real Open-Meteo Archive data across 8 cities."
            ),
        ),
        st.Page(
            "app_pages/terrain_analysis.py",
            title="Terrain & elevation",
            icon=":material/landscape:",
            help=(
                "Copernicus DEM GLO-90 elevation, slope (degrees), and relative "
                "low-lying terrain analysis worldwide."
            ),
        ),
        st.Page(
            "app_pages/flood_assessment.py",
            title="Flood-risk assessment",
            url_path="flood_risk",
            icon=":material/flood:",
            help=(
                "Explainable weighted flood-risk index and unofficial early "
                "warning panel combining rainfall, DEM terrain, and hydrology."
            ),
        ),
    ],
}

current_page = st.navigation(pages, position="sidebar")
render_sidebar()

render_top_bar(
    title=current_page.title,
    icon=current_page.icon,
    location=st.session_state.get("selected_location"),
)
current_page.run()
