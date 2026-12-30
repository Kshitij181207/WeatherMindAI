"""DEM-based Terrain & Elevation Analysis page powered by Copernicus DEM GLO-90."""

from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from src.charts import (
    build_elevation_histogram_chart,
    build_elevation_map_chart,
    build_slope_class_chart,
    build_slope_map_chart,
)
from src.config import COPERNICUS_DEM_ATTRIBUTION, DEM_MAX_SPAN_DEG
from src.terrain import (
    DEMDataError,
    analyze_region_terrain,
    bbox_from_center_radius,
)


@st.cache_data(show_spinner=False)
def _cached_terrain_analysis(
    west: float,
    south: float,
    east: float,
    north: float,
    center_lat: float,
    center_lon: float,
    region_label: str,
) -> dict[str, Any]:
    """Cache DEM processing results for identical region requests."""
    return analyze_region_terrain(
        bbox=(round(west, 4), round(south, 4), round(east, 4), round(north, 4)),
        center_lat=center_lat,
        center_lon=center_lon,
        region_label=region_label,
    )


st.badge("Copernicus DEM GLO-90 (~90 m DSM)", icon=":material/landscape:", color="green")
st.caption(
    "Real elevation and slope analysis derived from Copernicus DEM GLO-90 GeoTIFF tiles "
    "(AWS Open Data, no API key required). GLO-90 is a **Digital Surface Model (DSM)**: "
    "heights include surface features such as buildings and tree canopies, not bare earth alone."
)

st.info(
    "**Topographic context only — not a flood prediction:** Relatively low elevation or flat "
    "slope alone does **not** confirm flood risk. Flood-risk assessment requires rainfall, "
    "drainage, soil, river networks, and hydrology (see **Flood-risk assessment**).",
    title="Important interpretation note",
    icon=":material/info:",
)

sidebar_loc: dict[str, Any] | None = st.session_state.get("selected_location")

mode = st.segmented_control(
    "Region selection mode",
    options=["Selected city + radius", "Custom bounding box"],
    default="Selected city + radius",
    key="terrain_selection_mode",
)

bbox: tuple[float, float, float, float] | None = None
center_lat: float | None = None
center_lon: float | None = None
region_label = "Selected region"

if mode == "Custom bounding box":
    default_lat = float(sidebar_loc["latitude"]) if sidebar_loc else 51.51
    default_lon = float(sidebar_loc["longitude"]) if sidebar_loc else -0.13
    with st.form("terrain_bbox_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            west = st.number_input("West lon (°)", value=round(default_lon - 0.12, 3), min_value=-180.0, max_value=180.0, step=0.05)
        with c2:
            east = st.number_input("East lon (°)", value=round(default_lon + 0.12, 3), min_value=-180.0, max_value=180.0, step=0.05)
        with c3:
            south = st.number_input("South lat (°)", value=round(default_lat - 0.12, 3), min_value=-85.0, max_value=85.0, step=0.05)
        with c4:
            north = st.number_input("North lat (°)", value=round(default_lat + 0.12, 3), min_value=-85.0, max_value=85.0, step=0.05)
        st.caption(f"Maximum span: {DEM_MAX_SPAN_DEG:.1f}° × {DEM_MAX_SPAN_DEG:.1f}° (prevents oversized raster downloads).")
        run_bbox = st.form_submit_button("Analyze region", icon=":material/landscape:", width="content")
    if run_bbox or "terrain_last_bbox" not in st.session_state:
        bbox = (float(west), float(south), float(east), float(north))
        st.session_state["terrain_last_bbox"] = bbox
    else:
        bbox = st.session_state["terrain_last_bbox"]
    center_lat = (bbox[1] + bbox[3]) / 2.0
    center_lon = (bbox[0] + bbox[2]) / 2.0
    region_label = f"Custom ({center_lat:.2f}, {center_lon:.2f})"
else:
    if not sidebar_loc:
        st.info("Search for a city in the sidebar to analyze its terrain.", icon=":material/search:")
        st.stop()
    radius_km = st.segmented_control(
        "Analysis radius around city",
        options=[5, 10, 15, 25],
        default=10,
        format_func=lambda km: f"{km} km",
        key="terrain_radius_km",
    )
    active_radius = radius_km or 10
    center_lat = float(sidebar_loc["latitude"])
    center_lon = float(sidebar_loc["longitude"])
    region_label = f"{sidebar_loc['display_label']} ({active_radius} km radius)"
    try:
        bbox = bbox_from_center_radius(center_lat, center_lon, active_radius)
    except DEMDataError as exc:
        st.error(str(exc), title="Invalid region", icon=":material/error:")
        st.stop()

assert bbox is not None and center_lat is not None and center_lon is not None

with st.spinner(f"Downloading/processing Copernicus DEM GLO-90 for {region_label}..."):
    try:
        terrain = _cached_terrain_analysis(
            west=bbox[0],
            south=bbox[1],
            east=bbox[2],
            north=bbox[3],
            center_lat=center_lat,
            center_lon=center_lon,
            region_label=region_label,
        )
    except DEMDataError as exc:
        st.error(str(exc), title="DEM data unavailable", icon=":material/error:")
        st.stop()

if terrain["missing_tiles"]:
    st.warning(
        "Some intersecting tiles had no land coverage (likely open ocean) and were "
        f"left as nodata: {', '.join(terrain['missing_tiles'])}.",
        icon=":material/warning:",
    )

elev_stats = terrain["elevation_summary"]
slope_stats = terrain["slope_summary"]
st.caption(
    f"**{region_label}** · BBox `[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]` · "
    f"Source CRS `{terrain['source_crs']}` · Slope CRS `{terrain['projected_crs']}` "
    f"({terrain['resolution_m'][0]:.1f}×{terrain['resolution_m'][1]:.1f} m/px) · "
    f"Tiles: `{', '.join(terrain['tiles_used'])}`"
)

# --- Summary KPI cards ---
center_elev_label = (
    f"{terrain['center_elevation_m']:.1f} m"
    if terrain["center_elevation_m"] is not None
    else "N/A"
)
with st.container(horizontal=True):
    st.metric("Point elevation", value=center_elev_label, border=True)
    st.metric("Min elevation", value=f"{elev_stats['min_m']:.1f} m", border=True)
    st.metric("Max elevation", value=f"{elev_stats['max_m']:.1f} m", border=True)
    st.metric("Mean elevation", value=f"{elev_stats['mean_m']:.1f} m", border=True)
    st.metric("Mean slope", value=f"{slope_stats['mean_deg']:.1f}°", border=True)
    st.metric("Max slope", value=f"{slope_stats['max_deg']:.1f}°", border=True)

tab_maps, tab_dist, tab_meta = st.tabs(
    ["Elevation & slope maps", "Distribution & slope bands", "Metadata & downloads"]
)

# --- Tab 1: Interactive elevation & slope maps ---
with tab_maps:
    st.plotly_chart(
        build_elevation_map_chart(
            terrain["display_elevation"],
            terrain["display_lons"],
            terrain["display_lats"],
            region_label=region_label,
            center_lat=center_lat,
            center_lon=center_lon,
        ),
        width="stretch",
        height=500,
        theme="streamlit",
        alt=f"Color-coded Copernicus DEM elevation map for {region_label}",
    )
    st.plotly_chart(
        build_slope_map_chart(
            terrain["display_slope"],
            terrain["display_lons"],
            terrain["display_lats"],
            region_label=region_label,
        ),
        width="stretch",
        height=500,
        theme="streamlit",
        alt=f"Terrain slope map in degrees for {region_label}",
    )

# --- Tab 2: Elevation histogram, low-lying threshold & slope classification ---
with tab_dist:
    valid_elev = terrain["raw_valid_elevations"]
    min_e, max_e = float(np.min(valid_elev)), float(np.max(valid_elev))
    default_thresh = float(elev_stats["p20_m"])
    if max_e > min_e:
        low_thresh = st.slider(
            "Relative low-lying elevation threshold (m)",
            min_value=min_e,
            max_value=max_e,
            value=min(max(default_thresh, min_e), max_e),
            step=max(round((max_e - min_e) / 100.0, 1), 0.5),
            key=f"terrain_low_thresh_{region_label}",
            help="Defaults to the region's 20th percentile elevation. Topographic indicator only.",
        )
    else:
        low_thresh = min_e

    low_share = float(np.mean(valid_elev <= low_thresh) * 100.0)
    st.caption(
        f"**{low_share:.1f}%** of valid DEM cells fall at or below **{low_thresh:.1f} m** "
        "(relative low-lying indicator only — not a flood-risk confirmation)."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            build_elevation_histogram_chart(valid_elev, low_thresh, region_label),
            width="stretch",
            theme="streamlit",
            alt=f"Elevation histogram for {region_label}",
        )
    with col_right:
        st.plotly_chart(
            build_slope_class_chart(terrain["slope_classes"]),
            width="stretch",
            theme="streamlit",
            alt=f"Percentage of terrain in each slope range for {region_label}",
        )

    st.subheader("Slope classification breakdown", anchor=False)
    st.dataframe(
        terrain["slope_classes"][["slope_class", "pixel_count", "area_pct"]],
        alt="Terrain slope classification table",
        hide_index=True,
        width="stretch",
        column_config={
            "slope_class": "Slope range",
            "pixel_count": st.column_config.NumberColumn("Grid cells", format="%d"),
            "area_pct": st.column_config.NumberColumn("Area share (%)", format="%.2f%%"),
        },
    )

# --- Tab 3: GeoPandas summary, nodata stats & GeoTIFF downloads ---
with tab_meta:
    st.subheader("Region summary (GeoPandas metadata)", anchor=False)
    gdf_display = terrain["region_gdf"].drop(columns=["geometry"]).copy()
    gdf_display["geometry_wkt"] = terrain["region_gdf"].geometry.to_wkt()
    st.dataframe(
        gdf_display,
        alt="GeoPandas spatial metadata summary for analyzed region",
        hide_index=True,
        width="stretch",
    )

    st.caption(
        f"Valid cells: **{elev_stats['valid_pixels']:,}** / {elev_stats['total_pixels']:,} "
        f"(nodata: **{elev_stats['nodata_pct']:.2f}%**) · "
        f"Median: **{elev_stats['median_m']:.1f} m** · Std dev: **{elev_stats['std_m']:.1f} m** · "
        f"P10 / P90: **{elev_stats['p10_m']:.1f} m / {elev_stats['p90_m']:.1f} m**"
    )

    dl_col1, dl_col2 = st.columns(2)
    elev_path = Path(terrain["elevation_tif_path"])
    slope_path = Path(terrain["slope_tif_path"])
    with dl_col1:
        if elev_path.exists():
            st.download_button(
                "Download elevation GeoTIFF",
                data=elev_path.read_bytes(),
                file_name=elev_path.name,
                mime="image/tiff",
                icon=":material/download:",
                width="stretch",
            )
    with dl_col2:
        if slope_path.exists():
            st.download_button(
                "Download slope GeoTIFF (UTM)",
                data=slope_path.read_bytes(),
                file_name=slope_path.name,
                mime="image/tiff",
                icon=":material/download:",
                width="stretch",
            )

st.caption(COPERNICUS_DEM_ATTRIBUTION)
