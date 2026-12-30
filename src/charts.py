"""Reusable Plotly chart builders for WeatherMind AI (pure Python, no UI code)."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_loader import celsius_to_fahrenheit


def _convert_temp_series(series: pd.Series, temp_unit: str) -> pd.Series:
    """Convert a Celsius pandas Series to Fahrenheit when requested."""
    if temp_unit == "°F":
        return series.apply(lambda v: celsius_to_fahrenheit(v) if pd.notna(v) else v)
    return series


# Unified dark environmental-intelligence design tokens for Plotly charts.
_CHART_FONT = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"
_CHART_TEXT = "#E6EDF3"
_CHART_MUTED = "#94A3B8"
_CHART_GRID = "rgba(148, 163, 184, 0.12)"
_CHART_HOVER_BG = "#161E28"
_CHART_HOVER_BORDER = "#24303F"
_TEAL = "#2DD4BF"
_CYAN = "#38BDF8"
_AMBER = "#D97706"
_MUTED_RED = "#C24141"
_SAGE = "#34D399"


def _apply_clean_layout(
    fig: go.Figure,
    title: str,
    y_title: str,
    height: int = 340,
) -> go.Figure:
    """Apply unified dark environmental-intelligence styling across charts."""
    fig.update_layout(
        title=dict(
            text=title,
            x=0.0,
            y=0.96,
            yanchor="top",
            font=dict(size=14, family=_CHART_FONT, color=_CHART_TEXT),
        ),
        font=dict(family=_CHART_FONT, color=_CHART_TEXT, size=12),
        yaxis_title=dict(text=y_title, font=dict(color=_CHART_MUTED, size=12)),
        xaxis=dict(gridcolor=_CHART_GRID, zerolinecolor=_CHART_GRID, tickfont=dict(color=_CHART_MUTED)),
        yaxis=dict(gridcolor=_CHART_GRID, zerolinecolor=_CHART_GRID, tickfont=dict(color=_CHART_MUTED)),
        height=height,
        hovermode="x unified",
        hoverlabel=dict(bgcolor=_CHART_HOVER_BG, bordercolor=_CHART_HOVER_BORDER, font=dict(family=_CHART_FONT, color=_CHART_TEXT)),
        margin=dict(l=16, r=16, t=78, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            font=dict(color=_CHART_MUTED, size=11),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_hourly_temperature_chart(
    hourly_df: pd.DataFrame,
    temp_unit: str,
    city_label: str,
) -> go.Figure:
    """Build an interactive hourly forecast temperature line chart."""
    temps = _convert_temp_series(hourly_df["temperature_c"], temp_unit)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hourly_df["time"],
            y=temps,
            mode="lines",
            name=f"Forecast temp ({temp_unit})",
            line=dict(color=_TEAL, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(45, 212, 191, 0.12)",
            customdata=hourly_df["condition"],
            hovertemplate=(
                f"%{{y:.1f}} {temp_unit}<br>"
                "Condition: %{customdata}<extra></extra>"
            ),
        )
    )
    return _apply_clean_layout(
        fig,
        title=f"Hourly forecast temperature — {city_label}",
        y_title=f"Temperature ({temp_unit})",
    )


def build_hourly_precipitation_chart(
    hourly_df: pd.DataFrame,
    city_label: str,
) -> go.Figure:
    """Build a combined hourly precipitation (mm) and probability (%) chart."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=hourly_df["time"],
            y=hourly_df["precipitation_mm"],
            name="Precipitation (mm)",
            marker_color="#0284c7",
            hovertemplate="%{y:.2f} mm<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_df["time"],
            y=hourly_df["precipitation_probability_pct"],
            name="Probability (%)",
            mode="lines",
            line=dict(color="#f59e0b", width=2, dash="dot"),
            hovertemplate="%{y:.0f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    _apply_clean_layout(
        fig,
        title=f"Hourly precipitation & probability — {city_label}",
        y_title="Precipitation (mm)",
    )
    fig.update_yaxes(title_text="Probability (%)", range=[0, 105], secondary_y=True)
    return fig


def build_hourly_humidity_wind_chart(
    hourly_df: pd.DataFrame,
    city_label: str,
) -> go.Figure:
    """Build a dual-axis hourly humidity (%) and wind speed (km/h) chart."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=hourly_df["time"],
            y=hourly_df["humidity_pct"],
            name="Humidity (%)",
            mode="lines",
            line=dict(color="#22c55e", width=2),
            hovertemplate="%{y:.0f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_df["time"],
            y=hourly_df["wind_speed_kmh"],
            name="Wind speed (km/h)",
            mode="lines",
            line=dict(color="#a78bfa", width=2),
            hovertemplate="%{y:.1f} km/h<extra></extra>",
        ),
        secondary_y=True,
    )

    _apply_clean_layout(
        fig,
        title=f"Hourly humidity & wind speed — {city_label}",
        y_title="Humidity (%)",
    )
    fig.update_yaxes(title_text="Humidity (%)", range=[0, 105], secondary_y=False)
    fig.update_yaxes(title_text="Wind speed (km/h)", secondary_y=True)
    return fig


def build_daily_forecast_chart(
    daily_df: pd.DataFrame,
    temp_unit: str,
    city_label: str,
) -> go.Figure:
    """Build a daily min/max forecast temperature chart."""
    tmax = _convert_temp_series(daily_df["temp_max_c"], temp_unit)
    tmin = _convert_temp_series(daily_df["temp_min_c"], temp_unit)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=tmax,
            mode="lines+markers",
            name=f"Max temp ({temp_unit})",
            line=dict(color="#f97316", width=2.5),
            hovertemplate=f"Max: %{{y:.1f}} {temp_unit}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=tmin,
            mode="lines+markers",
            name=f"Min temp ({temp_unit})",
            line=dict(color="#38bdf8", width=2.5),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.14)",
            hovertemplate=f"Min: %{{y:.1f}} {temp_unit}<extra></extra>",
        )
    )
    return _apply_clean_layout(
        fig,
        title=f"Daily forecast temperature range — {city_label}",
        y_title=f"Temperature ({temp_unit})",
        height=320,
    )


def build_historical_temperature_chart(
    hist_df: pd.DataFrame,
    temp_unit: str,
    city_label: str,
) -> go.Figure:
    """Build a historical daily min, mean, and max temperature chart."""
    tmax = _convert_temp_series(hist_df["temp_max_c"], temp_unit)
    tmean = _convert_temp_series(hist_df["temp_mean_c"], temp_unit)
    tmin = _convert_temp_series(hist_df["temp_min_c"], temp_unit)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=tmax,
            mode="lines",
            name=f"Max ({temp_unit})",
            line=dict(color="#f97316", width=1.8),
            hovertemplate=f"Max: %{{y:.1f}} {temp_unit}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=tmin,
            mode="lines",
            name=f"Min ({temp_unit})",
            line=dict(color="#38bdf8", width=1.8),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate=f"Min: %{{y:.1f}} {temp_unit}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=tmean,
            mode="lines+markers",
            name=f"Mean ({temp_unit})",
            line=dict(color="#facc15", width=2.4),
            marker=dict(size=4),
            hovertemplate=f"Mean: %{{y:.1f}} {temp_unit}<extra></extra>",
        )
    )
    return _apply_clean_layout(
        fig,
        title=f"Historical daily temperature — {city_label}",
        y_title=f"Temperature ({temp_unit})",
    )


def build_historical_precip_wind_chart(
    hist_df: pd.DataFrame,
    city_label: str,
) -> go.Figure:
    """Build a historical daily precipitation sum (mm) and max wind (km/h) chart."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=hist_df["date"],
            y=hist_df["precipitation_sum_mm"],
            name="Daily precipitation (mm)",
            marker_color="#0284c7",
            hovertemplate="%{y:.1f} mm<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=hist_df["wind_speed_max_kmh"],
            name="Max wind (km/h)",
            mode="lines+markers",
            line=dict(color="#a78bfa", width=2),
            marker=dict(size=4),
            hovertemplate="%{y:.1f} km/h<extra></extra>",
        ),
        secondary_y=True,
    )

    _apply_clean_layout(
        fig,
        title=f"Historical daily precipitation & peak wind — {city_label}",
        y_title="Precipitation (mm)",
    )
    fig.update_yaxes(title_text="Max wind (km/h)", secondary_y=True)
    return fig


def build_global_weather_map(
    weather_df: pd.DataFrame,
    layer: str,
    temp_unit: str,
    region_view: str = "World",
    projection: str = "natural earth",
    selected_label: str | None = None,
) -> go.Figure:
    """Build an interactive Plotly global weather map from real Open-Meteo data.

    Supports three selectable layers (``Temperature``, ``Precipitation``,
    ``Wind speed``), region zoom views, and marker click selection.
    """
    df = weather_df.copy()
    df["temp_display"] = _convert_temp_series(df["temperature_c"], temp_unit)

    if layer == "Precipitation":
        values = df["precipitation_mm"].fillna(0.0)
        colorscale = "Blues"
        colorbar_title = "Precip (mm)"
        cmin, cmax = 0.0, max(float(values.max()), 5.0)
        marker_sizes = (values.clip(lower=0.0) * 3.0 + 13.0).clip(upper=36.0)
    elif layer == "Wind speed":
        values = df["wind_speed_kmh"].fillna(0.0)
        colorscale = "Plasma"
        colorbar_title = "Wind (km/h)"
        cmin, cmax = 0.0, max(float(values.max()), 20.0)
        marker_sizes = (values.clip(lower=0.0) * 0.6 + 12.0).clip(upper=34.0)
    else:
        values = df["temp_display"]
        colorscale = "RdYlBu_r"
        colorbar_title = f"Temp ({temp_unit})"
        if temp_unit == "°F":
            cmin, cmax = 14.0, 104.0
        else:
            cmin, cmax = -10.0, 40.0
        marker_sizes = pd.Series(16.0, index=df.index)

    # Highlight the currently selected city with a larger, brighter marker border.
    is_selected = (
        df["display_label"] == selected_label
        if selected_label
        else pd.Series(False, index=df.index)
    )
    line_widths = [3.0 if sel else 1.2 for sel in is_selected]
    line_colors = ["#ffffff" if sel else "#0f172a" for sel in is_selected]
    final_sizes = [
        float(sz) + 6.0 if sel else float(sz)
        for sz, sel in zip(marker_sizes, is_selected)
    ]

    hover_text = [
        (
            f"<b>{row['display_label']}</b><br>"
            f"Condition: {row['condition']}<br>"
            f"Temperature: {row['temp_display']:.1f} {temp_unit}<br>"
            f"Humidity: {row['humidity_pct']:.0f}%<br>"
            f"Precipitation: {row['precipitation_mm']:.1f} mm<br>"
            f"Wind: {row['wind_speed_kmh']:.1f} km/h ({row['wind_compass']})<br>"
            f"Coords: {row['latitude']:.2f}, {row['longitude']:.2f}<br>"
            f"Source: {row['data_source']}"
        )
        if pd.notna(row["temp_display"])
        else f"<b>{row['display_label']}</b><br>Weather unavailable"
        for _, row in df.iterrows()
    ]

    fig = go.Figure(
        data=go.Scattergeo(
            lon=df["longitude"],
            lat=df["latitude"],
            text=df["name"],
            mode="markers+text",
            textposition="top center",
            textfont=dict(size=11),
            hovertext=hover_text,
            hoverinfo="text",
            customdata=df["display_label"].tolist(),
            marker=dict(
                size=final_sizes,
                color=values,
                colorscale=colorscale,
                cmin=cmin,
                cmax=cmax,
                showscale=True,
                colorbar=dict(title=colorbar_title, thickness=14, len=0.72),
                line=dict(width=line_widths, color=line_colors),
                opacity=0.92,
            ),
        )
    )

    geo_config: dict = dict(
        projection_type=projection,
        showland=True,
        landcolor="#1C2532",
        showocean=True,
        oceancolor="#0D141C",
        showcountries=True,
        countrycolor="rgba(148, 163, 184, 0.32)",
        showcoastlines=True,
        coastlinecolor="rgba(148, 163, 184, 0.48)",
        showlakes=False,
        bgcolor="rgba(0,0,0,0)",
    )

    scope_map = {
        "World": "world",
        "Africa": "africa",
        "Asia": "asia",
        "Europe": "europe",
        "North America": "north america",
        "South America": "south america",
    }
    if region_view in scope_map:
        geo_config["scope"] = scope_map[region_view]
    elif region_view == "Oceania":
        geo_config["scope"] = "world"
        geo_config["center"] = dict(lat=-25, lon=140)
        geo_config["projection_rotation"] = dict(lon=140, lat=-25)
        geo_config["projection_scale"] = 3.2

    fig.update_layout(
        geo=geo_config,
        height=540,
        margin=dict(l=0, r=0, t=26, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_model_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """Build a grouped bar chart comparing MAE and RMSE across models."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=comparison_df["model"],
            y=comparison_df["mae"],
            name="MAE (mm/day)",
            marker_color=_TEAL,
            hovertemplate="%{x}<br>MAE: %{y:.3f} mm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=comparison_df["model"],
            y=comparison_df["rmse"],
            name="RMSE (mm/day)",
            marker_color=_AMBER,
            hovertemplate="%{x}<br>RMSE: %{y:.3f} mm<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Test error comparison (lower is better)",
            x=0.0,
            y=0.96,
            yanchor="top",
            font=dict(size=14, family=_CHART_FONT, color=_CHART_TEXT),
        ),
        font=dict(family=_CHART_FONT, color=_CHART_TEXT, size=12),
        yaxis_title=dict(text="Error (mm/day)", font=dict(color=_CHART_MUTED)),
        xaxis=dict(gridcolor=_CHART_GRID, tickfont=dict(color=_CHART_MUTED)),
        yaxis=dict(gridcolor=_CHART_GRID, tickfont=dict(color=_CHART_MUTED)),
        hoverlabel=dict(bgcolor=_CHART_HOVER_BG, bordercolor=_CHART_HOVER_BORDER, font=dict(family=_CHART_FONT, color=_CHART_TEXT)),
        barmode="group",
        height=350,
        margin=dict(l=16, r=16, t=78, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(color=_CHART_MUTED, size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_actual_vs_predicted_chart(
    preds_df: pd.DataFrame,
    city_name: str,
    model_name: str,
    show_persistence: bool = False,
) -> go.Figure:
    """Plot actual historical rainfall alongside ML model predictions on test year."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=preds_df["date"],
            y=preds_df["target_precip_mm"],
            name="Actual rainfall (mm)",
            marker_color="rgba(56, 189, 248, 0.50)",
            hovertemplate="Actual: %{y:.1f} mm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=preds_df["date"],
            y=preds_df["predicted_precip_mm"],
            name=f"Predicted ({model_name})",
            mode="lines",
            line=dict(color=_AMBER, width=2.2),
            hovertemplate="Predicted: %{y:.2f} mm<extra></extra>",
        )
    )
    if show_persistence and "baseline_persistence_mm" in preds_df.columns:
        fig.add_trace(
            go.Scatter(
                x=preds_df["date"],
                y=preds_df["baseline_persistence_mm"],
                name="Persistence baseline (Lag-1)",
                mode="lines",
                line=dict(color="#94a3b8", width=1.4, dash="dot"),
                hovertemplate="Lag-1: %{y:.1f} mm<extra></extra>",
            )
        )
    return _apply_clean_layout(
        fig,
        title=f"Actual vs. predicted daily rainfall — {city_name} (held-out test year)",
        y_title="Precipitation (mm/day)",
        height=390,
    )


def build_feature_importance_chart(
    importances: list[dict],
    top_n: int = 12,
) -> go.Figure:
    """Build a horizontal bar chart of permutation feature importances."""
    top_items = list(reversed(importances[:top_n]))
    features = [item["feature"] for item in top_items]
    values = [item["importance_mean"] for item in top_items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=_TEAL,
            hovertemplate="%{y}: +%{x:.4f} RMSE when shuffled<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Top {len(top_items)} features (permutation importance)",
            x=0.0,
            y=0.96,
            yanchor="top",
            font=dict(size=15),
        ),
        xaxis_title="Increase in test RMSE (mm/day) when feature is shuffled",
        height=390,
        margin=dict(l=16, r=16, t=64, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_elevation_map_chart(
    elev_grid,
    lons,
    lats,
    region_label: str,
    center_lat: float | None = None,
    center_lon: float | None = None,
) -> go.Figure:
    """Build an interactive color-coded elevation heatmap with lat/lon axes."""
    fig = go.Figure(
        go.Heatmap(
            z=elev_grid,
            x=lons,
            y=lats,
            colorscale="Earth",
            colorbar=dict(title="Elev (m)", thickness=14),
            hovertemplate="Lon: %{x:.4f}°<br>Lat: %{y:.4f}°<br>Elevation: %{z:.1f} m<extra></extra>",
        )
    )
    if center_lat is not None and center_lon is not None:
        fig.add_trace(
            go.Scatter(
                x=[center_lon],
                y=[center_lat],
                mode="markers",
                name="Selected point",
                marker=dict(size=11, color="#ffffff", line=dict(color="#0f172a", width=2)),
                hovertemplate=f"{region_label}<br>Lon: %{{x:.4f}}°<br>Lat: %{{y:.4f}}°<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(
            text=f"Elevation map (m) — {region_label}",
            x=0.0,
            y=0.97,
            yanchor="top",
            font=dict(size=14, family=_CHART_FONT, color=_CHART_TEXT),
        ),
        font=dict(family=_CHART_FONT, color=_CHART_TEXT, size=12),
        xaxis_title=dict(text="Longitude (°)", font=dict(color=_CHART_MUTED)),
        yaxis_title=dict(text="Latitude (°)", font=dict(color=_CHART_MUTED)),
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=500,
        margin=dict(l=16, r=16, t=58, b=24),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_slope_map_chart(
    slope_grid,
    lons,
    lats,
    region_label: str,
) -> go.Figure:
    """Build an interactive slope heatmap in degrees with lat/lon axes."""
    fig = go.Figure(
        go.Heatmap(
            z=slope_grid,
            x=lons,
            y=lats,
            colorscale="YlOrRd",
            zmin=0.0,
            colorbar=dict(title="Slope (°)", thickness=14),
            hovertemplate="Lon: %{x:.4f}°<br>Lat: %{y:.4f}°<br>Slope: %{z:.1f}°<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Terrain slope (degrees) — {region_label}",
            x=0.0,
            y=0.97,
            yanchor="top",
            font=dict(size=14, family=_CHART_FONT, color=_CHART_TEXT),
        ),
        font=dict(family=_CHART_FONT, color=_CHART_TEXT, size=12),
        xaxis_title=dict(text="Longitude (°)", font=dict(color=_CHART_MUTED)),
        yaxis_title=dict(text="Latitude (°)", font=dict(color=_CHART_MUTED)),
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=500,
        margin=dict(l=16, r=16, t=58, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_elevation_histogram_chart(
    valid_elevations,
    low_lying_threshold_m: float,
    region_label: str,
) -> go.Figure:
    """Build an elevation distribution histogram with a low-lying threshold line."""
    # Sample cleanly if huge so browser stays instant.
    sample = valid_elevations
    if len(sample) > 40000:
        step = max(1, len(sample) // 40000)
        sample = sample[::step]

    fig = go.Figure(
        go.Histogram(
            x=sample,
            nbinsx=40,
            marker_color="#38bdf8",
            name="Elevation pixels",
            hovertemplate="Elevation: %{x:.0f} m<br>Pixels: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=low_lying_threshold_m,
        line_dash="dash",
        line_color="#f59e0b",
        line_width=2,
        annotation_text=f"Low-lying threshold ({low_lying_threshold_m:.0f} m)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=dict(
            text="Elevation distribution (m)",
            x=0.0,
            y=0.96,
            yanchor="top",
            font=dict(size=15),
        ),
        xaxis_title="Elevation (m)",
        yaxis_title="Grid cell count",
        height=340,
        margin=dict(l=16, r=16, t=64, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_slope_class_chart(slope_classes_df: pd.DataFrame) -> go.Figure:
    """Build a bar chart showing terrain area percentage by slope band."""
    colors = [_SAGE, _TEAL, "#CA8A04", _AMBER, _MUTED_RED]
    fig = go.Figure(
        go.Bar(
            x=slope_classes_df["slope_class"],
            y=slope_classes_df["area_pct"],
            marker_color=colors[: len(slope_classes_df)],
            text=[f"{pct:.1f}%" for pct in slope_classes_df["area_pct"]],
            textposition="outside",
            hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    ymax = max(float(slope_classes_df["area_pct"].max()), 10.0) * 1.18
    fig.update_layout(
        title=dict(
            text="Terrain area by slope classification",
            x=0.0,
            y=0.96,
            yanchor="top",
            font=dict(size=15),
        ),
        yaxis_title="Share of analyzed area (%)",
        yaxis=dict(range=[0, ymax]),
        height=340,
        margin=dict(l=16, r=16, t=64, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_flood_susceptibility_map(
    susceptibility_grid,
    drainage_mask,
    lons,
    lats,
    region_label: str,
    center_lat: float,
    center_lon: float,
    overall_score: float,
    risk_label: str,
) -> go.Figure:
    """Build an accessible heatmap of estimated terrain/hydrology susceptibility.

    Explicitly NOT a validated flood inundation boundary.
    """
    fig = go.Figure(
        go.Heatmap(
            z=susceptibility_grid,
            x=lons,
            y=lats,
            colorscale="Cividis",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Suscept. (0–1)", thickness=14),
            hovertemplate=(
                "Lon: %{x:.4f}°<br>Lat: %{y:.4f}°<br>"
                "Est. susceptibility: %{z:.2f}<extra></extra>"
            ),
        )
    )

    # Overlay estimated DEM-derived drainage paths (top 5% D8 flow accumulation).
    if drainage_mask is not None and drainage_mask.any():
        r_idx, c_idx = (drainage_mask).nonzero()
        if len(r_idx) > 800:
            step = max(1, len(r_idx) // 800)
            r_idx, c_idx = r_idx[::step], c_idx[::step]
        fig.add_trace(
            go.Scatter(
                x=lons[c_idx],
                y=lats[r_idx],
                mode="markers",
                name="Est. drainage path (DEM)",
                marker=dict(size=3.2, color="#38bdf8", opacity=0.72),
                hovertemplate="DEM flow-accumulation path<br>Lon: %{x:.4f}°, Lat: %{y:.4f}°<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[center_lon],
            y=[center_lat],
            mode="markers",
            name=f"{risk_label} ({overall_score:.1f}/100)",
            marker=dict(size=12, color="#ffffff", line=dict(color="#0f172a", width=2.2)),
            hovertemplate=(
                f"<b>{region_label}</b><br>"
                f"Risk index: {overall_score:.1f}/100 ({risk_label})<br>"
                "Lon: %{x:.4f}°, Lat: %{y:.4f}°<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text="Estimated susceptibility & DEM drainage paths (not inundation boundary)",
            x=0.0,
            y=0.97,
            yanchor="top",
            font=dict(size=14, family=_CHART_FONT, color=_CHART_TEXT),
        ),
        font=dict(family=_CHART_FONT, color=_CHART_TEXT, size=12),
        xaxis_title=dict(text="Longitude (°)", font=dict(color=_CHART_MUTED)),
        yaxis_title=dict(text="Latitude (°)", font=dict(color=_CHART_MUTED)),
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=520,
        margin=dict(l=16, r=16, t=72, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_risk_contribution_chart(
    contributions: dict[str, float],
    effective_weights: dict[str, float],
) -> go.Figure:
    """Build a horizontal bar chart showing weighted points toward the 0–100 score."""
    labels = [
        f"{k.title()} ({effective_weights.get(k, 0.0) * 100:.1f}% wt)"
        for k in ("exposure", "hydrology", "terrain", "rainfall")
    ]
    values = [contributions.get(k, 0.0) for k in ("exposure", "hydrology", "terrain", "rainfall")]
    colors = ["#64748B", _CYAN, _TEAL, _AMBER]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f} pts" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f} points<extra></extra>",
        )
    )
    xmax = max(max(values), 15.0) * 1.25
    fig.update_layout(
        title=dict(
            text="Weighted risk score contributions (points out of 100)",
            x=0.0,
            y=0.96,
            yanchor="top",
            font=dict(size=14, family=_CHART_FONT, color=_CHART_TEXT),
        ),
        font=dict(family=_CHART_FONT, color=_CHART_TEXT, size=12),
        xaxis_title=dict(text="Contribution (points)", font=dict(color=_CHART_MUTED)),
        xaxis=dict(range=[0, xmax], gridcolor=_CHART_GRID),
        yaxis=dict(gridcolor=_CHART_GRID),
        hoverlabel=dict(bgcolor=_CHART_HOVER_BG, bordercolor=_CHART_HOVER_BORDER, font=dict(family=_CHART_FONT, color=_CHART_TEXT)),
        height=310,
        margin=dict(l=16, r=16, t=60, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_glofas_discharge_chart(glofas_df: pd.DataFrame, city_label: str) -> go.Figure:
    """Build a line chart of GloFAS v4 modeled river discharge (m³/s)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=glofas_df["date"],
            y=glofas_df["river_discharge_m3s"],
            name="Modeled discharge (m³/s)",
            mode="lines+markers",
            line=dict(color="#38bdf8", width=2.2),
            marker=dict(size=4),
            hovertemplate="%{y:.2f} m³/s<extra></extra>",
        )
    )
    if "river_discharge_max_m3s" in glofas_df.columns:
        fig.add_trace(
            go.Scatter(
                x=glofas_df["date"],
                y=glofas_df["river_discharge_max_m3s"],
                name="Ensemble max (m³/s)",
                mode="lines",
                line=dict(color="#f59e0b", width=1.6, dash="dot"),
                hovertemplate="Max: %{y:.2f} m³/s<extra></extra>",
            )
        )
    return _apply_clean_layout(
        fig,
        title=f"GloFAS v4 modeled discharge (~5 km grid) — {city_label}",
        y_title="Discharge (m³/s)",
        height=300,
    )
