# Scientific Methodology

## 1. Rainfall Forecasting (`src/preprocessing.py`, `src/ml_rainfall.py`)
- **Task:** Next-day total precipitation **amount regression** (`mm/day`, includes melted snow in cold climates). Distinct from binary rain/no-rain classification.
- **Training data:** 5 years of real Open-Meteo Archive daily observations (`2021-12-27` to `2026-12-25`, **14,600 rows**, zero missing cells, zero duplicates) across **8 diverse cities**: Delhi, London, New York, Tokyo, Singapore, Sydney, Cairo, São Paulo.
- **Leakage prevention:** Every lag and rolling feature uses strictly shifted past observations (`<= t - 1`). Split chronologically per city (`2022-01-03..2025-12-26` train = `11,632` rows; `2025-12-27..2026-12-25` held-out test = `2,912` rows).
- **Features (26):** Past rainfall lags/rolling sums/streak, temperature lag/range/delta, humidity lag/rolling/delta, wind lag/rolling, **sea-level pressure (`pressure_msl_mean`)** lag & 1d/3d tendencies, cyclical day-of-year/month `sin`/`cos`, latitude, longitude, elevation, and one-hot city name.
- **Held-out metrics (negative predictions clipped at `0.0 mm`):**
  - Baseline: Persistence (Lag-1) — `MAE 3.996`, `RMSE 9.873`, `R² -0.394`
  - Baseline: City-Month Mean — `MAE 3.880`, `RMSE 8.076`, `R² 0.067`
  - **Ridge Regression (selected)** — `MAE 3.726`, `MedAE 2.211`, `RMSE 7.814`, `R² 0.127`, `Bias -0.075`, `Spearman r 0.589` (**+20.9% RMSE skill vs. Persistence**, beats Lag-1 in **8/8 cities**)
  - HistGradientBoosting Regressor — `MAE 3.728`, `RMSE 7.834`, `R² 0.122`
  - Random Forest Regressor — `MAE 3.831`, `RMSE 7.854`, `R² 0.118`

## 2. Terrain & Elevation Analysis (`src/terrain.py`)
- Uses **Copernicus DEM GLO-90** (~90 m Digital Surface Model, `EPSG:4326`, meters above EGM2008).
- Downloads only intersecting 1°×1° tiles (`<= 1.0° × 1.0°`, max 4 tiles) and caches under `data/raw/dem/`.
- Masks raster `nodata` explicitly to `NaN` both before and after slope calculation.
- Reprojects cropped DEM into the **local UTM zone** (`EPSG:326xx` North / `EPSG:327xx` South) so horizontal `(dx, dy)` and vertical `(dz)` share meter units before computing slope in degrees via `np.gradient`.
- Classifies terrain into **Flat (`0–2°`)**, **Gentle (`2–5°`)**, **Moderate (`5–15°`)**, **Steep (`15–30°`)**, and **Very steep (`>30°`)**.
- Flags relative low-lying cells (default 20th percentile) strictly as a *topographic indicator*, not confirmed flood risk.

## 3. Hydrological Proxies (`src/hydrology.py`)
- Computes **estimated** DEM-derived proxies from cached clipped GeoTIFFs (zero extra downloads):
  - **Local depression:** `(11×11 neighborhood mean) - pixel elevation` (m).
  - **D8 steepest-descent flow accumulation:** vectorized NumPy neighbor lookup + monotonic high-to-low routing on a downsampled (`≤ 120×120`) UTM grid.
  - **Topographic Wetness Index (TWI) proxy:** `ln(specific catchment area / max(tan(slope), 0.005))`.
- Optionally integrates **GloFAS v4** modeled river discharge (`m³/s`, ~5 km grid) when baseline mean `> 1.0 m³/s`.

## 4. Weighted Flood-Risk Index & Early Warning (`src/flood_risk.py`, `src/early_warning.py`)
- **Configurable default weights:** Rainfall `40%`, Terrain `25%`, Hydrology `25%`, Exposure `10%` (optional; transparently redistributed when unavailable → `44.4% / 27.8% / 27.8%`).
- **Missing data:** Unavailable observations remain `None` (never coerced to `0.0`).
- **Preliminary tiers (`0–100`, not flood probabilities):** `0–20` Low Risk · `21–40` Moderate Risk · `41–60` High Risk · `61–80` Very High Risk · `81–100` Critical Risk.
- **Hazard-trigger gate:** Preserves the raw weighted susceptibility score while holding dry conditions (`<1 mm` current, `<3 mm/24 h`, `<5 mm/72 h`, no GloFAS surge `>=1.5×`) at **Low Risk** and capping sub-threshold rain at **Moderate Risk**.
- Detailed equations and normalization bounds live in [FLOOD_RISK_METHODOLOGY.md](FLOOD_RISK_METHODOLOGY.md).
