"""Integrated Flood-Risk Assessment & Early Warning System (/flood_risk).

Combines real Open-Meteo rainfall forecasts, cached Copernicus DEM GLO-90 terrain
data, DEM-derived hydrological proxies (+ optional GloFAS modeled discharge), and
optional user-supplied exposure scenarios into an explainable 0–100 risk index.
"""

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    build_flood_susceptibility_map,
    build_glofas_discharge_chart,
    build_risk_contribution_chart,
)
from src.config import (
    COPERNICUS_DEM_ATTRIBUTION,
    FLOOD_DEFAULT_WEIGHTS,
    FLOOD_RISK_TIERS,
)
from src.early_warning import generate_flood_alert
from src.flood_risk import assess_flood_risk
from src.hydrology import compute_dem_hydrology_from_geotiff
from src.terrain import DEMDataError, analyze_region_terrain, bbox_from_center_radius
from src.weather_api import (
    WeatherAPIError,
    fetch_current_and_forecast,
    fetch_glofas_discharge,
)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_weather(lat: float, lon: float) -> dict[str, Any]:
    return fetch_current_and_forecast(lat, lon, forecast_days=7)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_glofas(lat: float, lon: float) -> dict[str, Any]:
    return fetch_glofas_discharge(lat, lon, past_days=14, forecast_days=7)


@st.cache_data(show_spinner=False)
def _cached_terrain_and_hydro(
    lat: float,
    lon: float,
    radius_km: int,
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bbox = bbox_from_center_radius(lat, lon, radius_km)
    terrain = analyze_region_terrain(
        bbox=bbox,
        center_lat=lat,
        center_lon=lon,
        region_label=label,
    )
    hydro = compute_dem_hydrology_from_geotiff(
        elevation_tif_path=terrain["elevation_tif_path"],
        center_lat=lat,
        center_lon=lon,
    )
    return terrain, hydro


location: dict[str, Any] | None = st.session_state.get("selected_location")
if not location:
    st.info(
        "Use the sidebar **Search city worldwide** box to choose a location.",
        title="No city selected",
        icon=":material/search:",
    )
    st.stop()

radius_km = st.segmented_control(
    "Terrain & hydrology analysis radius",
    options=[5, 10, 15],
    default=10,
    format_func=lambda km: f"{km} km",
    key="flood_radius_km",
)
active_radius = radius_km or 10

# --- Fetch all real inputs with explicit, honest error capture ---
weather_bundle: dict[str, Any] | None = None
weather_error: str | None = None
terrain_res: dict[str, Any] | None = None
hydro_res: dict[str, Any] | None = None
terrain_error: str | None = None
glofas_bundle: dict[str, Any] | None = None
glofas_error: str | None = None

with st.spinner(f"Assessing rainfall, DEM terrain, and hydrology for {location['display_label']}..."):
    try:
        weather_bundle = _cached_weather(location["latitude"], location["longitude"])
    except WeatherAPIError as exc:
        weather_error = str(exc)

    try:
        terrain_res, hydro_res = _cached_terrain_and_hydro(
            round(float(location["latitude"]), 4),
            round(float(location["longitude"]), 4),
            active_radius,
            f"{location['display_label']} ({active_radius} km)",
        )
    except (DEMDataError, FileNotFoundError, ValueError) as exc:
        terrain_error = str(exc)

    try:
        glofas_bundle = _cached_glofas(location["latitude"], location["longitude"])
    except WeatherAPIError as exc:
        glofas_error = str(exc)

if weather_error:
    st.warning(f"Rainfall API unavailable: {weather_error}", icon=":material/warning:")
if terrain_error:
    st.warning(f"DEM terrain/hydrology unavailable: {terrain_error}", icon=":material/warning:")
if glofas_error:
    st.caption(f"GloFAS river discharge unavailable: {glofas_error}")

if not weather_bundle and not terrain_res:
    st.error(
        "Neither live rainfall data nor DEM terrain data could be loaded for this location.",
        title="Assessment unavailable",
        icon=":material/error:",
    )
    st.stop()

# Configurable weights & optional exposure scenario (stored in session state).
w_rain = st.session_state.get("flood_w_rain", FLOOD_DEFAULT_WEIGHTS["rainfall"])
w_terr = st.session_state.get("flood_w_terr", FLOOD_DEFAULT_WEIGHTS["terrain"])
w_hydro = st.session_state.get("flood_w_hydro", FLOOD_DEFAULT_WEIGHTS["hydrology"])
w_exp = st.session_state.get("flood_w_exp", FLOOD_DEFAULT_WEIGHTS["exposure"])
enable_exp = st.session_state.get("flood_enable_exp", False)
manual_exp = st.session_state.get("flood_manual_exp", 0.5) if enable_exp else None

assessment = assess_flood_risk(
    location=location,
    weather_bundle=weather_bundle,
    terrain_result=terrain_res,
    hydro_result=hydro_res,
    glofas_bundle=glofas_bundle,
    manual_exposure_score=manual_exp,
    weights={
        "rainfall": w_rain,
        "terrain": w_terr,
        "hydrology": w_hydro,
        "exposure": w_exp,
    },
)
alert = generate_flood_alert(assessment)

# --- Top status & headline KPIs ---
st.badge(
    f"Alert: {alert['risk_label']} · Susceptibility index {assessment['overall_score']:.1f} / 100",
    icon=":material/flood:",
    color=alert["risk_color"],
)
st.caption(
    f"**{location['display_label']}** · Lat {location['latitude']:.2f}, Lon {location['longitude']:.2f} · "
    f"Assessed `{assessment['assessed_at_utc']}` · "
    "**Preliminary weighted risk index — NOT a validated probability of flooding or official warning.**"
)

def _comp_kpi(key: str) -> tuple[str, str]:
    comp = assessment["components"][key]
    eff_w = assessment["effective_weights"][key]
    if not comp["available"]:
        return "N/A", "Weight redistributed"
    return f"{comp['score'] * 100:.0f} / 100", f"Eff. weight {eff_w * 100:.1f}%"

r_val, r_delta = _comp_kpi("rainfall")
t_val, t_delta = _comp_kpi("terrain")
h_val, h_delta = _comp_kpi("hydrology")
e_val, e_delta = _comp_kpi("exposure")

with st.container(horizontal=True):
    st.metric("Susceptibility index", value=f"{assessment['overall_score']:.1f} / 100", delta=alert["risk_label"], border=True)
    st.metric("Rainfall risk", value=r_val, delta=r_delta, border=True)
    st.metric("Terrain risk", value=t_val, delta=t_delta, border=True)
    st.metric("Hydrology proxy", value=h_val, delta=h_delta, border=True)
    st.metric("Exposure", value=e_val, delta=e_delta, border=True)

# --- Early warning & alert panel ---
with st.container(border=True):
    st.subheader(f"Early warning notice: {alert['headline']}", anchor=False)
    rain_sum = alert["rainfall_forecast_summary"]
    st.markdown(
        f"**Unofficial WeatherMind AI assessment** for **{alert['location_label']}** · "
        f"Alert tier: **{alert['risk_label']}** · Weighted score: **{alert['risk_score']:.1f}/100** · "
        f"Main drivers: {', '.join(alert['main_contributing_factors'])}"
    )
    if alert.get("trigger_note"):
        st.info(alert["trigger_note"], icon=":material/info:")
    if rain_sum["accum_24h_mm"] is not None:
        st.caption(
            f"Rainfall context (Open-Meteo): Current {rain_sum['current_mm']} mm · "
            f"24h {rain_sum['accum_24h_mm']} mm · 48h {rain_sum['accum_48h_mm']} mm · "
            f"72h {rain_sum['accum_72h_mm']} mm (observed `{rain_sum['observed_time']}`)"
        )
    st.markdown("**Recommended precautions:**")
    for act in alert["recommended_actions"]:
        st.markdown(f"- {act}")
    st.caption(
        "Distinct from official IMD, NWS, or local disaster-management emergency alerts. "
        "Always follow official authorities."
    )

tab_overview, tab_breakdown, tab_config, tab_sources = st.tabs(
    ["Risk map & overview", "Component breakdown", "Weights & scenario", "Sources & limitations"]
)

# --- Tab 1: Susceptibility map & risk contribution chart ---
with tab_overview:
    if hydro_res and terrain_res:
        st.plotly_chart(
            build_flood_susceptibility_map(
                susceptibility_grid=hydro_res["susceptibility_grid"],
                drainage_mask=hydro_res["drainage_mask"],
                lons=hydro_res["display_lons"],
                lats=hydro_res["display_lats"],
                region_label=location["display_label"],
                center_lat=float(location["latitude"]),
                center_lon=float(location["longitude"]),
                overall_score=assessment["overall_score"],
                risk_label=assessment["risk_label"],
            ),
            width="stretch",
            height=520,
            theme="streamlit",
            alt=f"Estimated terrain and hydrology flood susceptibility map for {location['display_label']}",
        )
        st.caption(
            "Map shows **estimated terrain & DEM-derived drainage susceptibility (0–1)** — "
            "it is **not** a validated high-resolution flood inundation boundary."
        )
    else:
        st.info("DEM susceptibility map unavailable for this location.", icon=":material/info:")

    st.plotly_chart(
        build_risk_contribution_chart(
            assessment["contributions_points"],
            assessment["effective_weights"],
        ),
        width="stretch",
        theme="streamlit",
        alt="Weighted points contributed by each active flood-risk component",
    )

    if glofas_bundle is not None:
        gs = glofas_bundle["summary"]
        st.plotly_chart(
            build_glofas_discharge_chart(glofas_bundle["daily"], location["display_label"]),
            width="stretch",
            theme="streamlit",
            alt=f"GloFAS v4 modeled river discharge estimate for {location['display_label']}",
        )
        if not gs["channel_active"]:
            st.caption(
                f"Note: Nearest GloFAS ~5 km grid cell reports baseline mean "
                f"**{gs['baseline_mean_m3s']} m³/s** (likely does not align with the main river channel), "
                "so it was excluded from the hydrology risk score rather than counted as zero risk."
            )

# --- Tab 2: Detailed sub-indicator breakdown & explanations ---
with tab_breakdown:
    st.subheader("Why this score was produced", anchor=False)
    for reason in assessment["explanations"]:
        st.markdown(f"- {reason}")

    rows: list[dict[str, Any]] = []
    for pillar, comp in assessment["components"].items():
        if comp["sub_scores"]:
            for sub_name, sub_val in comp["sub_scores"].items():
                rows.append(
                    {
                        "pillar": pillar.title(),
                        "indicator": sub_name,
                        "normalized_0_1": sub_val,
                        "status": "Active",
                    }
                )
        for missing_name in comp["missing_indicators"]:
            rows.append(
                {
                    "pillar": pillar.title(),
                    "indicator": missing_name,
                    "normalized_0_1": None,
                    "status": "Unavailable / excluded",
                }
            )
    st.dataframe(
        pd.DataFrame(rows),
        alt="Normalized flood-risk sub-indicators and availability status",
        hide_index=True,
        width="stretch",
        column_config={
            "pillar": "Component",
            "indicator": "Sub-indicator",
            "normalized_0_1": st.column_config.NumberColumn("Normalized (0–1)", format="%.3f"),
            "status": "Status",
        },
    )

# --- Tab 3: Configurable weights & optional exposure scenario ---
with tab_config:
    st.caption(
        "Default weights (Rainfall 40%, Terrain 25%, Hydrology 25%, Exposure 10%) are "
        "initial configurable engineering defaults — not calibrated universal constants."
    )
    wc1, wc2, wc3, wc4 = st.columns(4)
    with wc1:
        st.slider("Rainfall weight", 0.0, 1.0, float(FLOOD_DEFAULT_WEIGHTS["rainfall"]), 0.05, key="flood_w_rain")
    with wc2:
        st.slider("Terrain weight", 0.0, 1.0, float(FLOOD_DEFAULT_WEIGHTS["terrain"]), 0.05, key="flood_w_terr")
    with wc3:
        st.slider("Hydrology weight", 0.0, 1.0, float(FLOOD_DEFAULT_WEIGHTS["hydrology"]), 0.05, key="flood_w_hydro")
    with wc4:
        st.slider("Exposure weight", 0.0, 1.0, float(FLOOD_DEFAULT_WEIGHTS["exposure"]), 0.05, key="flood_w_exp")

    st.toggle(
        "Supply optional manual exposure scenario (no live population dataset connected)",
        value=False,
        key="flood_enable_exp",
    )
    if st.session_state.get("flood_enable_exp"):
        st.slider(
            "User-supplied exposure level (0 = rural/low, 1 = dense urban/high)",
            0.0,
            1.0,
            0.5,
            0.05,
            key="flood_manual_exp",
        )

    st.subheader("Preliminary risk classification thresholds", anchor=False)
    tier_rows = [
        {"classification": label, "score_range": f"{int(low)}–{int(high)}"}
        for label, low, high, _ in FLOOD_RISK_TIERS
    ]
    st.dataframe(pd.DataFrame(tier_rows), alt="Preliminary flood risk tiers", hide_index=True, width="content")

# --- Tab 4: Sources, caveats, and data freshness ---
with tab_sources:
    st.markdown(
        """
- **Rainfall:** Open-Meteo Weather Forecast API (`OPEN_METEO_CURRENT`, `OPEN_METEO_FORECAST`).
- **Terrain:** Copernicus DEM GLO-90 (~90 m Digital Surface Model, cached GeoTIFFs reused from Step 5).
- **Hydrology proxies:** DEM-derived local depression, D8 flow-accumulation proxy, and Topographic Wetness Index (`COPERNICUS_DEM_DERIVED_ESTIMATE`) — **estimated, not observed**.
- **River discharge (optional indicator):** Open-Meteo Flood API (`OPEN_METEO_GLOFAS_MODELED`, ~5 km coarse grid) — **modeled estimate, not a local river gauge**.
- **Exposure:** Disabled by default because no verified global population/infrastructure raster is bundled; weight is transparently redistributed.
        """
    )
    st.subheader("Active caveats", anchor=False)
    for cav in alert["caveats"]:
        st.markdown(f"- {cav}")
    st.caption(COPERNICUS_DEM_ATTRIBUTION)
