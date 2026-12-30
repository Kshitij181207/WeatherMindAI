# WeatherMind AI — System Architecture & SIH Demonstration Guide

## A. System Architecture

```mermaid
flowchart LR
    A["Open-Meteo APIs<br/>(Geocoding, Forecast, Archive, Flood)"] --> B["src/weather_api.py"]
    C["Copernicus DEM GLO-90<br/>(AWS Open Data, ~90 m DSM)"] --> D["src/terrain.py"]
    B --> E["src/preprocessing.py<br/>(Leakage-free lags & splits)"]
    E --> F["src/ml_rainfall.py<br/>(Ridge, RF, HistGB)"]
    D --> G["src/hydrology.py<br/>(TWI, D8 flow, depression)"]
    B --> H["src/flood_risk.py<br/>(Weighted 0–100 index)"]
    D --> H
    G --> H
    H --> I["src/early_warning.py<br/>(Hazard-gated alerts)"]
    B --> J["Streamlit UI<br/>(6 Active Pages)"]
    F --> J
    D --> J
    I --> J
```

## B. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Runtime & Web UI** | Python 3.14.8, Streamlit 1.69.0 |
| **Data & Numerics** | Pandas 3.1.2, NumPy 2.6.0, SciPy 1.18.1 |
| **Machine Learning** | Scikit-learn 1.10.0 (Ridge, RandomForest, HistGradientBoosting), Joblib 1.6.0 |
| **Geospatial & DEM** | Rasterio 1.5.2, GeoPandas 1.2.1, PyProj 3.8.0, Shapely 2.2.0 |
| **Visualization** | Plotly 7.3.0 (time series, Scattergeo world/globe maps, heatmaps, bars) |
| **Weather Data Sources** | Open-Meteo Forecast, Geocoding, Archive, and Flood (GloFAS v4) APIs |
| **Elevation Source** | Copernicus DEM GLO-90 (~90 m DSM, European Space Agency / AWS Open Data) |
| **Testing** | pytest (`requirements-dev.txt`), headless HTTP & browser verification |

## C. Scientific Methodology Summary

1. **Rainfall Forecasting (`/forecast`):**
   - Trained strictly on **14,600 real daily Open-Meteo Archive observations** (5 years, 8 diverse cities: Delhi, London, New York, Tokyo, Singapore, Sydney, Cairo, São Paulo). Zero synthetic data used.
   - Strict chronological split (`2022-01-03..2025-12-26` train, `2025-12-27..2026-12-25` held-out test).
   - Held-out results: **Ridge Regression** selected (`MAE 3.726 mm`, `MedAE 2.211 mm`, `RMSE 7.814 mm`, `R² 0.127`, `Bias -0.075 mm`, `Spearman r 0.589`), beating the Persistence baseline by **20.9% RMSE** across **8/8 cities**.
2. **Terrain & Elevation (`/terrain_analysis`):**
   - Real Copernicus DEM GLO-90 tiles cached under `data/raw/dem/`.
   - Automatic local UTM reprojection so horizontal and vertical units are both meters before computing slope in degrees.
   - Point elevations cross-checked against Open-Meteo across 8 cities (mean absolute difference `5.1 m`).
3. **Flood-Risk Assessment & Early Warning (`/flood_risk`):**
   - Explainable weighted index (`0–100`): Rainfall `40%`, Terrain `25%`, Hydrology `25%`, Exposure `10%` (optional; transparently redistributed when disabled).
   - Hazard-trigger gate prevents false `Moderate`/`High` active alerts during completely dry conditions while always showing the raw weighted susceptibility score.
   - See [FLOOD_RISK_METHODOLOGY.md](FLOOD_RISK_METHODOLOGY.md) for exact equations, thresholds, and assumptions.

## D. Key Limitations (Honest Scientific Disclosure)

- **DEM resolution:** GLO-90 (~90 m) is a **Digital Surface Model** (includes buildings and trees), not bare-earth DTM or LiDAR.
- **Rainfall model scope:** Trained on 8 representative cities; single-station daily lags cannot match full satellite/radar NWP models, and errors are larger on extreme wet days (`MAE 6.07 mm`) than dry days (`MAE 2.21 mm`).
- **Hydrology proxies:** D8 flow accumulation and TWI are terrain-derived *estimates*; GloFAS ~5 km river discharge may miss narrow channels (auto-excluded when baseline `≤ 1.0 m³/s`).
- **Flood-risk calibration:** No independent historical flood-inundation/damage label set is bundled yet, so the `0–100` score is **not** a calibrated flood probability and is **not** an official government/IMD warning.
- **Exposure:** No live global population/asset raster is bundled; optional user scenario slider only.

## E. SIH Demonstration Scenarios

| # | Scenario | How to Show | Data Type |
| --- | --- | --- | --- |
| 1 | **Normal / Dry conditions** | Search **Haridwar** or **Cairo** on `/flood_risk` | **Real** Open-Meteo + DEM (raw susceptibility ~31–34, alert gated at `Low Risk`) |
| 2 | **Incoming rain + active river surge** | Search **Tokyo** on `/flood_risk` | **Real** Open-Meteo (`27.2 mm/72 h`) + GloFAS (`2.98×` modeled surge) |
| 3 | **Mountainous terrain** | Search **Zurich** on `/terrain_analysis` | **Real** Copernicus DEM GLO-90 (`384.5–903.2 m`, max slope `38.3°`) |
| 4 | **Low-lying urban basin** | Search **Mumbai** or **London** on `/terrain_analysis` & `/maps` | **Real** Copernicus DEM + Open-Meteo live observations |
| 5 | **Extreme monsoon / storm sensitivity** | Open `/forecast` → **Delhi** (`2024-07-31`, `201.1 mm/d`) or show `test_flood_risk.py` heavy-rain scenario | **Real** archive peak event sensitivity (`Very High Risk`) / **Controlled test fixture** |

*(Also mention the isolated **Step 1 synthetic sample** tab inside `/` strictly as an offline UI layout fixture — never mixed with real observations or ML training.)*

## F. Deployment Readiness (Streamlit Community Cloud / Local)

- **Entry point:** `streamlit_app.py`
- **Dependencies:** `requirements.txt` (runtime only; dev tests isolated in `requirements-dev.txt`)
- **Secrets:** None required today (`.env.example` and `.streamlit/secrets.toml.example` provided; real secrets gitignored).
- **Theme/server config:** `.streamlit/config.toml` (`headless = true`, `gatherUsageStats = false`).
- **Caveat for cloud hosting:** Free ephemeral filesystems reset cached `data/raw/dem/` tiles on container restart (they re-download transparently on demand from AWS Open Data).
- **Pre-deployment note:** Not publicly deployed yet — deploy only after explicit approval.
