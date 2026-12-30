"""Reusable formatting, header, and status display helpers."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import celsius_to_fahrenheit


def format_temperature(temp_c: float | None, unit: str) -> str:
    """Format a Celsius temperature value in the selected display unit."""
    if temp_c is None or pd.isna(temp_c):
        return "N/A"
    if unit == "°F":
        return f"{celsius_to_fahrenheit(float(temp_c)):.1f} °F"
    return f"{float(temp_c):.1f} °C"


def format_value(value: float | int | None, suffix: str = "", decimals: int = 1) -> str:
    """Format an optional numeric value cleanly for KPI cards."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{decimals}f}{suffix}"


def render_top_bar(
    title: str,
    icon: str,
    location: dict[str, Any] | None,
) -> None:
    """Render a compact, consistent top navigation header across all pages."""
    head_left, head_right = st.columns([4.5, 1.1], vertical_alignment="center")
    with head_left:
        st.title(title, icon=icon, anchor=False)
        if location:
            elev = location.get("elevation_m")
            elev_txt = f" · {float(elev):.0f} m" if elev is not None and not pd.isna(elev) else ""
            st.caption(
                f":material/location_on: **{location['display_label']}** "
                f"({float(location['latitude']):.2f}, {float(location['longitude']):.2f}{elev_txt}) "
                f"· Checked `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
            )
    with head_right:
        if st.button(
            "Refresh",
            icon=":material/refresh:",
            help="Clear cached API responses and reload fresh data.",
            width="stretch",
            key="global_refresh_btn",
        ):
            st.cache_data.clear()
            st.rerun()


def render_location_caption(location: dict[str, Any], metadata: dict[str, Any]) -> None:
    """Display standardized geographical coordinates, elevation, and timezone."""
    lat = metadata.get("latitude", location.get("latitude"))
    lon = metadata.get("longitude", location.get("longitude"))
    elev = metadata.get("elevation_m", location.get("elevation_m"))
    tz = metadata.get("timezone", location.get("timezone", "UTC"))
    elev_text = f"{float(elev):.0f} m" if elev is not None and not pd.isna(elev) else "N/A"
    st.caption(
        f"**{location['display_label']}** · "
        f"Lat {float(lat):.2f}, Lon {float(lon):.2f} · "
        f"Elevation {elev_text} · Timezone {tz}"
    )


def render_planned_page(summary: str, next_deliverables: list[str]) -> None:
    """Display an honest placeholder for features scheduled in later steps."""
    st.badge("Planned — not implemented yet", icon=":material/schedule:", color="blue")
    st.info(summary, title="Step 1 foundation placeholder", icon=":material/info:")

    with st.container(border=True):
        st.subheader("Planned capabilities", anchor=False)
        for item in next_deliverables:
            st.markdown(f"- {item}")
