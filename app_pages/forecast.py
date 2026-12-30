"""AI-based rainfall amount forecasting dashboard (Scikit-learn)."""

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    build_actual_vs_predicted_chart,
    build_feature_importance_chart,
    build_model_comparison_chart,
)
from src.ml_rainfall import load_rainfall_artifacts, predict_next_day_rainfall
from src.weather_api import (
    WeatherAPIError,
    fetch_historical_weather,
    geocode_city,
    get_default_historical_range,
)


@st.cache_resource(show_spinner=False)
def _load_saved_model_bundle() -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Load the saved Scikit-learn model and evaluation artifacts once."""
    return load_rainfall_artifacts()


@st.cache_data(ttl=86400, show_spinner=False)
def _cached_geocode_first(city_name: str) -> dict[str, Any] | None:
    matches = geocode_city(city_name, count=1)
    return matches[0] if matches else None


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_recent_archive(latitude: float, longitude: float) -> pd.DataFrame:
    """Fetch the most recent 14 completed Open-Meteo archive days for inference."""
    start_date, end_date = get_default_historical_range(days=14)
    return fetch_historical_weather(latitude, longitude, start_date, end_date)["daily"]


try:
    model, metadata, test_preds_df = _load_saved_model_bundle()
except FileNotFoundError as exc:
    st.error(str(exc), title="Trained model not found", icon=":material/error:")
    st.stop()

selected_model_name = metadata["selected_model"]
trained_cities: list[str] = metadata["trained_cities"]
comparison_df = pd.DataFrame(metadata["model_comparison"])
best_row = comparison_df[comparison_df["model"] == selected_model_name].iloc[0]

st.badge(
    f"AI rainfall regression · {selected_model_name}",
    icon=":material/rainy:",
    color="blue",
)
st.caption(
    f"Trained on **real Open-Meteo Archive observations** ({metadata['train_rows']:,} train rows, "
    f"{metadata['train_date_range']['start']} to {metadata['train_date_range']['end']}) and evaluated "
    f"chronologically on {metadata['test_rows']:,} held-out rows "
    f"({metadata['test_date_range']['start']} to {metadata['test_date_range']['end']}). "
    f"Zero synthetic data used."
)

st.info(
    "**Regression (amount), not classification (rain/no-rain):** This model estimates expected "
    "next-day total precipitation in **mm/day** (including melted snow in cold climates). "
    "It is trained only on the 8 listed cities and is **not** a validated global NWP forecast.",
    title="Model scope & task type",
    icon=":material/info:",
)

# --- Summary KPIs for the selected model ---
per_city = metadata["per_city_test_metrics"]
beats_count = sum(1 for item in per_city.values() if item["beats_persistence"])

with st.container(horizontal=True):
    st.metric("Selected model", value=selected_model_name, border=True)
    st.metric("Test MAE", value=f"{best_row['mae']:.3f} mm", border=True)
    st.metric("Test RMSE", value=f"{best_row['rmse']:.3f} mm", border=True)
    st.metric("Test R²", value=f"{best_row['r2']:.3f}", border=True)
    st.metric(
        "Beats lag-1 baseline",
        value=f"{beats_count}/{len(per_city)} cities",
        border=True,
    )

# --- City selector (highlights if sidebar city is outside training set) ---
sidebar_loc = st.session_state.get("selected_location")
default_city_idx = 0
if sidebar_loc and sidebar_loc.get("name") in trained_cities:
    default_city_idx = trained_cities.index(sidebar_loc["name"])
elif sidebar_loc and sidebar_loc.get("name") not in trained_cities:
    st.warning(
        f"**{sidebar_loc['display_label']}** is outside the 8-city training set. "
        "Showing results for the trained cities below to avoid misleading global claims.",
        icon=":material/warning:",
    )

chosen_city = st.selectbox(
    "Select a trained city to inspect",
    options=trained_cities,
    index=default_city_idx,
    key="forecast_city_select",
)

tab_eval, tab_estimate, tab_importance, tab_audit = st.tabs(
    [
        "Actual vs. predicted",
        "Experimental next-day estimate",
        "Feature importance & limits",
        "Training dataset audit",
    ]
)

# --- Tab 1: Model comparison & actual vs. predicted historical rainfall ---
with tab_eval:
    show_baseline = st.toggle(
        "Overlay persistence baseline (Lag-1)",
        value=False,
        key="forecast_show_baseline",
    )
    city_preds = test_preds_df[test_preds_df["city_name"] == chosen_city].sort_values("date")
    st.plotly_chart(
        build_actual_vs_predicted_chart(
            city_preds,
            city_name=chosen_city,
            model_name=selected_model_name,
            show_persistence=show_baseline,
        ),
        width="stretch",
        theme="streamlit",
        alt=f"Actual historical rainfall compared with {selected_model_name} predictions for {chosen_city}",
    )

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.plotly_chart(
            build_model_comparison_chart(comparison_df),
            width="stretch",
            theme="streamlit",
            alt="MAE and RMSE comparison across baseline and Scikit-learn rainfall regression models",
        )
    with col_right:
        st.subheader("Overall model comparison", anchor=False)
        st.dataframe(
            comparison_df[["model", "kind", "mae", "rmse", "r2"]],
            alt="Evaluation metrics table comparing baselines and ML regression models",
            hide_index=True,
            width="stretch",
            column_config={
                "model": "Model",
                "kind": "Type",
                "mae": st.column_config.NumberColumn("MAE (mm)", format="%.3f"),
                "rmse": st.column_config.NumberColumn("RMSE (mm)", format="%.3f"),
                "r2": st.column_config.NumberColumn("R²", format="%.3f"),
            },
        )

    st.subheader("Per-city test performance (regional differences)", anchor=False)
    city_metric_rows = [
        {
            "city": city,
            "test_rows": vals["test_rows"],
            "actual_mean_mm": vals["actual_mean_mm"],
            "actual_max_mm": vals["actual_max_mm"],
            "model_mae": vals["model_mae"],
            "model_rmse": vals["model_rmse"],
            "persistence_rmse": vals["persistence_rmse"],
            "model_r2": vals["model_r2"],
            "beats_persistence": vals["beats_persistence"],
        }
        for city, vals in per_city.items()
    ]
    st.dataframe(
        pd.DataFrame(city_metric_rows),
        alt="Per-city held-out test metrics showing regional rainfall forecast differences",
        hide_index=True,
        width="stretch",
        column_config={
            "city": "City",
            "test_rows": "Test days",
            "actual_mean_mm": st.column_config.NumberColumn("Actual mean (mm)", format="%.2f"),
            "actual_max_mm": st.column_config.NumberColumn("Actual max (mm)", format="%.1f"),
            "model_mae": st.column_config.NumberColumn("MAE (mm)", format="%.2f"),
            "model_rmse": st.column_config.NumberColumn("RMSE (mm)", format="%.2f"),
            "persistence_rmse": st.column_config.NumberColumn("Lag-1 RMSE", format="%.2f"),
            "model_r2": st.column_config.NumberColumn("R²", format="%.3f"),
            "beats_persistence": "Beats Lag-1",
        },
    )

# --- Tab 2: Live experimental next-day estimate from real archive inputs ---
with tab_estimate:
    st.caption(
        "Fetches the latest completed real Open-Meteo Archive observations for "
        f"**{chosen_city}** and runs `{selected_model_name}` to estimate the next day's "
        "expected precipitation amount (mm)."
    )
    with st.spinner(f"Loading latest completed observations for {chosen_city}..."):
        try:
            city_loc = _cached_geocode_first(chosen_city)
            if not city_loc:
                raise WeatherAPIError(f"Could not geocode '{chosen_city}'.")
            recent_df = _cached_recent_archive(
                city_loc["latitude"], city_loc["longitude"]
            )
            estimate = predict_next_day_rainfall(
                model=model,
                recent_history_df=recent_df,
                location=city_loc,
                city_name_for_model=chosen_city,
            )
        except (WeatherAPIError, ValueError) as exc:
            st.error(
                str(exc),
                title="Could not generate experimental estimate",
                icon=":material/error:",
            )
        else:
            st.badge(
                f"Experimental ML estimate for {estimate['target_date']} "
                f"(inputs through {estimate['based_on_last_date']})",
                icon=":material/science:",
                color="orange",
            )
            with st.container(horizontal=True):
                st.metric(
                    "Estimated rainfall",
                    value=f"{estimate['predicted_precip_mm']:.2f} mm",
                    border=True,
                )
                st.metric(
                    "Prior day actual",
                    value=f"{estimate['last_day_actual_mm']:.2f} mm",
                    border=True,
                )
                st.metric(
                    "Prior humidity",
                    value=f"{estimate['humidity_lag1_pct']:.0f}%",
                    border=True,
                )
                st.metric(
                    "MSL pressure",
                    value=f"{estimate['pressure_msl_lag1_hpa']:.1f} hPa",
                    delta=f"{estimate['pressure_diff_1d_hpa']:+.1f} hPa (1d)",
                    border=True,
                )
            st.caption(
                "Note: Because Open-Meteo Archive data lags a few days behind real time, "
                "this estimate targets the day immediately following the latest completed archive date. "
                "For live operational forecasts, use the **Global overview** page."
            )

# --- Tab 3: Feature importance & honest limitations ---
with tab_importance:
    st.plotly_chart(
        build_feature_importance_chart(metadata["feature_importances"], top_n=12),
        width="stretch",
        theme="streamlit",
        alt="Permutation feature importance ranking for the selected rainfall regression model",
    )
    with st.container(border=True):
        st.subheader("Known prediction limitations", anchor=False)
        for limitation in metadata["limitations"]:
            st.markdown(f"- {limitation}")

# --- Tab 4: Reproducible training dataset quality audit ---
with tab_audit:
    audit = metadata["data_quality_audit"]
    with st.container(horizontal=True):
        st.metric("Raw rows", value=f"{audit['total_rows']:,}", border=True)
        st.metric("Cities", value=audit["city_count"], border=True)
        st.metric("Duplicates", value=audit["duplicate_city_date_rows"], border=True)
        st.metric("Missing core cells", value=sum(audit["missing_by_column"].values()), border=True)
        st.metric("Invalid values", value=audit["negative_precip_rows"] + audit["negative_wind_rows"] + audit["invalid_humidity_rows"], border=True)

    st.caption(
        f"Archive window: **{audit['start_date']}** to **{audit['end_date']}** · "
        f"Source: `{metadata['data_source']}` · Trained at `{metadata['trained_at_utc']}`"
    )
    audit_rows = [{"city": c, **stats} for c, stats in audit["city_summary"].items()]
    st.dataframe(
        pd.DataFrame(audit_rows),
        alt="Per-city training dataset quality and rainfall statistics",
        hide_index=True,
        width="stretch",
        column_config={
            "city": "City",
            "rows": "Days",
            "start_date": "Start",
            "end_date": "End",
            "date_gaps": "Date gaps",
            "missing_core_cells": "Missing cells",
            "wet_day_pct": st.column_config.NumberColumn("Wet days (%)", format="%.1f%%"),
            "mean_daily_precip_mm": st.column_config.NumberColumn("Mean precip (mm)", format="%.2f"),
            "max_daily_precip_mm": st.column_config.NumberColumn("Max precip (mm)", format="%.1f"),
        },
    )
