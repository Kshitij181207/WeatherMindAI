# WeatherMind AI — Global Edition

**Integrated Weather Intelligence, Rainfall Forecasting, Terrain Analysis, and Flood-Risk Assessment Platform.**

![Python 3.14](https://img.shields.io/badge/Python-3.14-0F766E)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-0D9488)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.10-1E293B)
![Plotly](https://img.shields.io/badge/Plotly-7.3-1E293B)
![Data](https://img.shields.io/badge/Data-Open--Meteo%20%7C%20Copernicus%20DEM-38BDF8)

> **Short GitHub description:** *Global environmental intelligence platform built with Python, Streamlit, Scikit-learn, Plotly, Rasterio, and GeoPandas — combining live Open-Meteo weather, rainfall regression, Copernicus DEM GLO-90 terrain analysis, and explainable flood-risk screening.*

---

## Overview

WeatherMind AI is a modular, production-structured environmental intelligence application that lets users search any city worldwide and explore live weather, historical archives, global maps, machine-learning rainfall amount forecasts, satellite DEM terrain/slope analysis, and an explainable weighted flood-risk assessment with dynamic early warning notices.

All live observations, forecasts, historical records, elevation tiles, and modeled river discharge come from open, no-key-required scientific APIs. A small Step 1 synthetic CSV is kept strictly isolated on its own tab for offline layout testing and is **never** mixed with real data or ML training.

---

## Screenshots

| Global Overview (`/`)| Global Weather Map (`/maps`) |
| :---: | :---: |
| ![Global overview dashboard](docs/screenshots/global_overview.png) | ![Interactive global weather map](docs/screenshots/global_weather_map.png) |

| AI Rainfall Forecasting (`/forecast`) | Terrain & Elevation (`/terrain_analysis`) |
| :---: | :---: |
| ![AI rainfall forecasting dashboard](docs/screenshots/rainfall_forecast.png) | ![Copernicus DEM terrain and elevation analysis](docs/screenshots/terrain_elevation.png) |

| Flood-Risk Assessment (`/flood_risk`) |
| :---: |
| ![Flood-risk susceptibility heatmap and contribution chart](docs/screenshots/flood_risk.png) |

---

## Key Capabilities

1. **Global Overview (`/`)** — Live current weather KPIs, rainfall intelligence (`24 h / 48 h / 72 h`), rainfall-only flood-risk screening card, embedded interactive world map, hourly (`24 h`–`7 d`) and daily forecasts, plus an isolated Step 1 synthetic sample tab.
2. **Historical Weather Analysis (`/historical`)** — Open-Meteo Archive daily observations with `14d` / `30d` / `90d` presets, custom date ranges, interactive Plotly charts, and CSV export.
3. **Interactive Global Weather Maps (`/maps`)** — Plotly `Scattergeo` world/3D globe map powered by Open-Meteo's batch endpoint with selectable **Temperature**, **Precipitation**, and **Wind speed** layers, continent zoom views, click-to-inspect markers, and global city pinning.
4. **AI Rainfall Forecasting (`/forecast`)** — Leakage-free next-day precipitation amount regression (`Ridge Regression` selected against `Persistence`, `City-Month Mean`, `Random Forest`, and `HistGradientBoosting`) trained chronologically on 5 years of real observations across 8 cities.
5. **Terrain & Elevation Analysis (`/terrain_analysis`)** — **Copernicus DEM GLO-90** (~90 m DSM) tile retrieval, local UTM reprojection, slope calculation (degrees), 5-band slope classification, relative low-lying threshold explorer, GeoPandas metadata, and downloadable GeoTIFFs.
6. **Flood-Risk Assessment & Early Warning (`/flood_risk`)** — Explainable weighted `0–100` susceptibility index combining rainfall, DEM terrain, DEM-derived hydrology proxies (+ optional GloFAS v4 modeled discharge), and optional user-supplied exposure scenarios, with transparent weight redistribution and hazard-gated unofficial alert notices.

---

## System Architecture

```mermaid
flowchart LR
    OM["Open-Meteo APIs<br/>(Geocoding, Forecast, Archive, Flood)"] --> API["src/weather_api.py"]
    DEM["Copernicus DEM GLO-90<br/>(AWS Open Data)"] --> TERR["src/terrain.py"]
    API --> PREP["src/preprocessing.py"] --> ML["src/ml_rainfall.py"]
    TERR --> HYDRO["src/hydrology.py"]
    API --> RISK["src/flood_risk.py"]
    TERR --> RISK
    HYDRO --> RISK
    RISK --> WARN["src/early_warning.py"]
    ML --> UI["Streamlit Dashboard<br/>(6 Active Pages)"]
    RISK --> UI
    WARN --> UI
```

See [docs/architecture.md](docs/architecture.md) for full module responsibilities and data flow.

---

## Repository Structure

```text
WeatherMindAI/
├── .github/workflows/tests.yml      # GitHub Actions CI (Python 3.14 + pytest)
├── .streamlit/
│   ├── config.toml                  # Native dark theme & typography (Inter)
│   └── secrets.toml.example         # Optional future API secrets template
├── app_pages/                       # 6 Streamlit dashboard pages
├── components/                      # Shared top bar, sidebar search & formatters
├── data/
│   ├── sample/                      # Isolated Step 1 synthetic test CSV
│   ├── raw/                         # Ignored by Git (DEM tiles & archive CSV cache)
│   └── processed/                   # Ignored by Git (derived GeoTIFFs & features)
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   ├── data_sources.md
│   ├── limitations.md
│   ├── FLOOD_RISK_METHODOLOGY.md
│   └── screenshots/                 # Verified application screenshots
├── models/                          # Tracked trained artifacts (~280 KB total)
│   ├── rainfall_model.joblib
│   ├── model_metadata.json
│   └── test_predictions.csv
├── scripts/
│   └── train_rainfall_model.py      # Reproducible 5-year Open-Meteo ML training script
├── src/                             # Pure-Python backend, ML & geospatial modules
├── tests/                           # pytest suite (unit, integration, reliability)
├── .env.example
├── .gitignore
├── requirements.txt                 # Minimal runtime dependencies
├── requirements-dev.txt             # Testing dependencies (pytest)
└── streamlit_app.py                 # Main Streamlit entry point
```

---

## Technology Stack

- **App & UI:** Python `3.14`, Streamlit `>=1.57`, Inter & JetBrains Mono fonts
- **Data & ML:** Pandas, NumPy, SciPy, Scikit-learn, Joblib
- **Geospatial:** Rasterio, GeoPandas, PyProj, Shapely, Pyogrio
- **Visualization:** Plotly (`Scattergeo`, heatmaps, time series, bars)
- **APIs & DEM:** Open-Meteo (Forecast, Geocoding, Archive, Flood/GloFAS v4), Copernicus DEM GLO-90 (AWS Open Data)
- **Testing & CI:** pytest, GitHub Actions

---

## Methodology Highlights

- **Rainfall ML ([docs/methodology.md](docs/methodology.md)):** Held-out chronological test set (`N = 2,912`, `2025-12-27` → `2026-12-25`): **Ridge Regression** achieved `MAE 3.726 mm`, `MedAE 2.211 mm`, `RMSE 7.814 mm`, `R² 0.127`, `Bias -0.075 mm`, `Spearman r 0.589` — **+20.9% RMSE skill** over the Persistence baseline across **8/8 trained cities**.
- **Terrain DEM:** Automatic local UTM zone reprojection so horizontal and vertical units are both meters before computing slope in degrees. Cross-checked against Open-Meteo reference elevations across 8 cities (mean absolute difference `5.1 m`).
- **Flood-Risk Index ([docs/FLOOD_RISK_METHODOLOGY.md](docs/FLOOD_RISK_METHODOLOGY.md)):** Preliminary weighted index (`40%` rainfall, `25%` terrain, `25%` hydrology, `10%` optional exposure) with transparent weight redistribution for missing inputs and a dry-condition hazard-trigger gate. **Estimated susceptibility — not a validated flood probability.**

---

## Installation & Local Execution

**Supported Python version:** Python `3.14` (Windows, macOS, or Linux).

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/WeatherMindAI.git
cd WeatherMindAI

# 2. Create a virtual environment
py -3 -m venv .venv

# 3. Install runtime dependencies (PowerShell direct executable avoids script-policy blocks)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Launch WeatherMind AI
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

Open **`http://localhost:8501`** in your browser. No API keys are required.

*(Optional: retrain the rainfall model from scratch using `.\.venv\Scripts\python.exe scripts/train_rainfall_model.py`.)*

---

## Configuration

- Theme and server defaults live in `.streamlit/config.toml`.
- Optional environment variables are documented in `.env.example`.
- Optional future API secrets belong in `.streamlit/secrets.toml` (template: `.streamlit/secrets.toml.example`). Both `.env` and `.streamlit/secrets.toml` are excluded by `.gitignore`.

---

## Testing

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -v
```

Latest local run: **`16 passed in 7.35s`** (covering CSV loading, zero-leakage feature engineering, chronological splits, missing/corrupted model & DEM files, mocked API timeouts/errors, D8 hydrology & DEM caching, monotonic flood-risk sensitivity, and end-to-end chained pipeline integration).

---

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (verify `.venv/`, `.env`, `.streamlit/secrets.toml`, `data/raw/`, and `data/processed/` are ignored).
2. In Streamlit Community Cloud, select **New app** → choose your repo and branch → set **Main file path** to `streamlit_app.py` → choose Python `3.14` if available.
3. No secrets are required today. Downloaded Copernicus DEM tiles cache temporarily under `data/raw/dem/` and re-download cleanly on container restarts.

---

## Data Attribution & Known Limitations

> *Contains modified Copernicus DEM GLO-90 data. Source: Copernicus DEM, European Space Agency (ESA).*

Weather data powered by [Open-Meteo](https://open-meteo.com/en/docs).

See [docs/limitations.md](docs/limitations.md) for full scientific caveats: the rainfall model covers 8 cities only, GLO-90 is a ~90 m DSM (not bare-earth LiDAR), hydrology indicators are DEM-derived estimates, GloFAS is a ~5 km modeled grid, and the flood-risk index is **not** calibrated against historical flood-inundation records or an official government alert.

---

## Future Development

- Historical flood-event label calibration and formal validation metrics.
- Optional live population/built-up exposure raster integration (e.g., GHSL / WorldPop).
- Expanded multi-region rainfall model training and probabilistic precipitation classification.
