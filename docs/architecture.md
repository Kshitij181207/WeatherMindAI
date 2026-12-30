# System Architecture

WeatherMind AI separates user-interface code (`app_pages/`, `components/`) from pure-Python scientific, API, ML, and geospatial modules (`src/`).

## High-Level Architecture

```mermaid
flowchart LR
    subgraph Sources["External Open Data Sources"]
        OM["Open-Meteo APIs<br/>(Geocoding, Forecast, Archive, Flood)"]
        DEM["Copernicus DEM GLO-90<br/>(AWS Open Data, ~90 m DSM)"]
    end

    subgraph Core["Core Python Engine (src/)"]
        API["weather_api.py"]
        PREP["preprocessing.py"]
        ML["ml_rainfall.py"]
        TERR["terrain.py"]
        HYDRO["hydrology.py"]
        RISK["flood_risk.py"]
        WARN["early_warning.py"]
        CH["charts.py"]
    end

    subgraph UI["Streamlit Dashboard (streamlit_app.py)"]
        OV["Global overview (/)"]
        HI["Historical analysis (/historical)"]
        MP["Global weather maps (/maps)"]
        FC["Rainfall forecasting (/forecast)"]
        TA["Terrain & elevation (/terrain_analysis)"]
        FR["Flood-risk assessment (/flood_risk)"]
    end

    OM --> API
    DEM --> TERR
    API --> PREP --> ML
    TERR --> HYDRO
    API --> RISK
    TERR --> RISK
    HYDRO --> RISK
    RISK --> WARN
    API --> CH
    ML --> CH
    TERR --> CH
    HYDRO --> CH
    RISK --> CH
    CH --> UI
```

## Module Responsibilities

- **`streamlit_app.py`** — Entry point, session-state initialization, `st.navigation` routing (`url_path="flood_risk"` on `flood_assessment.py`), and shared top header bar.
- **`components/`** — Reusable sidebar city search, unit toggle, about popover, top bar, and formatting helpers.
- **`src/weather_api.py`** — Pure-Python Open-Meteo client with timeouts, structured errors, WMO code decoding, and batch coordinate queries.
- **`src/preprocessing.py`** — Raw data auditing, strictly lagged feature engineering, and chronological per-city train/test splitting.
- **`src/ml_rainfall.py`** — Baselines, Scikit-learn pipelines (`Ridge`, `Random Forest`, `HistGradientBoosting`), evaluation, persistence, and inference.
- **`src/terrain.py`** — Copernicus DEM GLO-90 tile lookup, cached download, mosaicking, clipping, nodata handling, local UTM reprojection, slope calculation, and GeoPandas metadata.
- **`src/hydrology.py`** — Vectorized D8 flow-accumulation proxy, local depression, Topographic Wetness Index (`TWI`), and `0–1` susceptibility surface.
- **`src/flood_risk.py`** — Configurable weighted `0–100` risk engine with linear normalization and transparent missing-data weight redistribution.
- **`src/early_warning.py`** — Hazard-triggered, unofficial alert generator with precautionary guidance and explicit caveats.
- **`src/charts.py`** — Unified Plotly chart and map builders matching the dark environmental-intelligence theme.
