# Data Sources & Attribution

| Source | Endpoint / Location | API Key | Label in App | Type |
| --- | --- | :---: | --- | --- |
| **Open-Meteo Geocoding API** | `https://geocoding-api.open-meteo.com/v1/search` | No | — | Place-name → coordinates |
| **Open-Meteo Weather Forecast API** | `https://api.open-meteo.com/v1/forecast` | No | `OPEN_METEO_CURRENT`, `OPEN_METEO_FORECAST` | Current weather + hourly/daily forecasts |
| **Open-Meteo Historical Archive API** | `https://archive-api.open-meteo.com/v1/archive` | No | `OPEN_METEO_ARCHIVE` | Past daily observations (~5-day lag) |
| **Open-Meteo Flood API (GloFAS v4)** | `https://flood-api.open-meteo.com/v1/flood` | No | `OPEN_METEO_GLOFAS_MODELED` | Modeled river discharge (~5 km grid; **not** a local gauge) |
| **Copernicus DEM GLO-90** | `https://copernicus-dem-90m.s3.amazonaws.com` | No | `COPERNICUS_DEM_DERIVED_ESTIMATE` | ~90 m Digital Surface Model (ESA / AWS Open Data) |
| **Step 1 Synthetic Sample CSV** | `data/sample/synthetic_global_weather_sample.csv` | — | `SYNTHETIC_SAMPLE` | Isolated offline layout fixture only (**never** used in ML or live views) |

## Required Attribution

> Contains modified Copernicus DEM GLO-90 data. Source: Copernicus DEM, European Space Agency (ESA).

Weather data provided by [Open-Meteo](https://open-meteo.com/en/docs) (CC BY 4.0 for non-commercial use; check Open-Meteo terms before commercial deployment).

## Large Files Not Committed to Git

- **`data/raw/dem/*.tif`** (~46 MB cached locally) — downloaded automatically on demand from AWS Open Data when analyzing a region.
- **`data/processed/dem/*.tif`** — regenerated automatically from raw tiles when terrain/flood analysis runs.
- **`data/raw/open_meteo_training_raw.csv` & `data/raw/cities/*.csv`** — regenerated reproducibly via:
  ```powershell
  python scripts/train_rainfall_model.py
  ```
- Small trained model artifacts under **`models/`** (~280 KB total) **are** tracked so fresh clones work out of the box.
