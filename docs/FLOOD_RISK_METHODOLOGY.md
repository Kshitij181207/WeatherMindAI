# WeatherMind AI — Flood-Risk Assessment Methodology

> **Important disclaimer:** WeatherMind AI's flood-risk score (`0–100`) is a **preliminary, explainable weighted susceptibility index**. It is **not** a validated probability of flooding, **not** a hydrodynamic inundation model, and **not** an official warning from IMD, NWS, or any disaster-management agency. Always follow official emergency guidance.

---

## 1. Architecture Overview

Step 6 integrates real outputs from Steps 2–5 without modifying or duplicating existing ML models or weather pipelines:

```text
Open-Meteo Forecast API (current + 24/48/72h hourly) ──┐
Copernicus DEM GLO-90 (cached GeoTIFFs via src/terrain)─┼──> src/hydrology.py ──┐
Open-Meteo Flood API (GloFAS v4 modeled discharge) ─────┘                       │
Optional user-supplied exposure scenario ───────────────────────────────────────┴──> src/flood_risk.py ──> src/early_warning.py ──> app_pages/flood_assessment.py (/flood_risk)
```

- **`src/hydrology.py`** — Derives local topographic depression, D8 steepest-descent flow accumulation proxy, Topographic Wetness Index (`TWI`) proxy, and a `0–1` spatial susceptibility surface from cached Copernicus DEM GLO-90 GeoTIFFs (using `scipy.ndimage` + NumPy, no extra raster downloads).
- **`src/flood_risk.py`** — Computes normalized `[0, 1]` sub-indicators, applies configurable weights with transparent redistribution for missing data, scores each pillar, maps `0–100` to preliminary risk classifications, and generates plain-English explanations.
- **`src/early_warning.py`** — Produces dynamic, unofficial alert notices containing risk score, drivers, rainfall context (`24h`/`48h`/`72h`), assessment UTC timestamp, recommended precautions, and data-freshness caveats.
- **`app_pages/flood_assessment.py` (mounted at `/flood_risk`)** — Interactive Streamlit dashboard reusing existing design tokens and cached APIs/DEM tiles.

---

## 2. Data Sources & Observed vs. Estimated Distinction

| Source | Type | Role | Caveats |
| --- | --- | --- | --- |
| **Open-Meteo Weather Forecast API** (`OPEN_METEO_CURRENT`, `OPEN_METEO_FORECAST`) | Current observation / NWP forecast | Current precip, peak hourly intensity, 24 h / 48 h / 72 h accumulated rainfall | Missing hours are never replaced with `0.0`. |
| **Copernicus DEM GLO-90** (`~90 m` DSM, ESA) | Satellite-derived Digital Surface Model | Elevation, slope (projected to local UTM), low-lying share | DSM includes buildings/tree canopy, not bare-earth DTM alone. |
| **DEM-derived hydrological proxies** (`COPERNICUS_DEM_DERIVED_ESTIMATE`) | Estimated from DSM | Local depression, D8 flow accumulation, TWI proxy | **Estimated terrain proxy — NOT observed river levels or drainage infrastructure.** |
| **Open-Meteo Flood API — GloFAS v4** (`OPEN_METEO_GLOFAS_MODELED`) | Modeled ~5 km global river discharge | Optional relative discharge anomaly (`forecast_max / baseline_mean`) | **Modeled coarse grid cell — NOT a local river gauge.** Automatically excluded when baseline mean ≤ `1.0 m³/s`. |
| **Exposure & Vulnerability** | Optional user scenario | Disabled by default (no live global population/asset raster bundled) | Weight transparently redistributed unless user enables manual scenario input. |

---

## 3. Weighting Methodology & Normalization

### Default Configurable Weights
| Component | Default Weight | Notes |
| --- | ---: | --- |
| **Rainfall intensity & accumulation** | 40% | Short-term intensity + multi-day accumulation |
| **Terrain vulnerability** | 25% | Flat slope, low-lying share, local depression |
| **Hydrological indicators** | 25% | TWI proxy, flow-accumulation proxy, active GloFAS anomaly |
| **Exposure & vulnerability** | 10% | Optional; redistributed proportionally when unavailable |

> When Exposure is disabled (default), effective weights become approximately **Rainfall 44.4%**, **Terrain 27.8%**, **Hydrology 27.8%**.

### Linear Normalization (`[low, high] → [0.0, 1.0]`)
All sub-indicators use `normalize_linear(value, low, high)` clipped to `[0.0, 1.0]`:

- `current_precip_mm`: `[0, 15]` mm/h (sub-weight 0.15)
- `peak_hourly_mm` (next 72 h): `[0, 25]` mm/h (sub-weight 0.25)
- `accum_24h_mm`: `[0, 65]` mm (sub-weight 0.25)
- `accum_48h_mm`: `[0, 110]` mm (sub-weight 0.20)
- `accum_72h_mm`: `[0, 150]` mm (sub-weight 0.15)
- `flat_slope_pct` (slope `< 2°`): `[15, 85]` % (sub-weight 0.35)
- `low_lying_pct` (within 5 m of local min or p20): `[5, 60]` % (sub-weight 0.35)
- `depression_pct` (below 11-cell surrounding mean by `> 1.5 m`): `[0, 30]` % (sub-weight 0.30)
- `twi_p90` (Topographic Wetness Index p90 proxy): `[5, 14]` (sub-weight 0.40)
- `high_accum_pct` (cells receiving `>= 15` upslope cells): `[2, 20]` % (sub-weight 0.35)
- `glofas_ratio` (`forecast_max / baseline_mean` when `baseline > 1.0 m³/s`): `[1.0, 3.0]` (sub-weight 0.25)

---

## 4. Risk Classification Thresholds (Preliminary)

| Score Range | Classification | Alert Headline |
| :---: | --- | --- |
| `0–20` | **Low Risk** | Normal monitoring |
| `21–40` | **Moderate Risk** | Monitor weather conditions |
| `41–60` | **High Risk** | Prepare for potential flooding |
| `61–80` | **Very High Risk** | Increased vigilance and precautionary action |
| `81–100` | **Critical Risk** | Urgent warning — follow official emergency guidance |

These thresholds are configurable and uncalibrated against historical flood-event inventories.

### Hazard-Trigger Gate (Early Warning Logic)
To prevent misleading false-positive alerts on flat, low-lying regions during **dry weather** (for example, Cairo or Haridwar with `0.0 mm` forecast rainfall):
- The raw weighted **susceptibility index** (`0–100`) is **always preserved and shown**.
- If current precip `< 1.0 mm`, 24 h `< 3.0 mm`, 72 h `< 5.0 mm`, and no GloFAS discharge surge (`>= 1.5x` baseline) is present, the active alert tier is held at **Low Risk**.
- If forecast rainfall has not reached heavy-rain trigger thresholds (`>= 25 mm/24 h` or `>= 50 mm/72 h` or GloFAS surge `>= 1.5x`), the active alert tier is capped at **Moderate Risk** with an explicit explanatory note.

---

## 5. Missing-Data Handling & Hydrological Assumptions

- Missing precipitation fields remain `None` (never coerced to `0.0`). Multi-hour sums require at least 75% valid hours.
- If a full pillar is unavailable (e.g., Exposure disabled, or DEM unavailable over open ocean), its weight is set to `0` and redistributed across available pillars so effective weights always sum to `1.0`.
- D8 flow accumulation runs on a downsampled (`≤ 120×120`) UTM-projected grid for interactive speed; it does **not** perform depression filling, culvert/storm-drain routing, or 2D shallow-water hydrodynamics.
- GloFAS ~5 km grid cells may miss narrower rivers (e.g., Ganges at Haridwar or Nile at Cairo depending on cell snapping). When baseline mean `≤ 1.0 m³/s`, the GloFAS indicator is explicitly excluded and noted in caveats.

---

## 6. Known Limitations & Future Validation

- Weights and normalization ranges are engineering priors, **not** statistically calibrated against observed flood damage or inundation records.
- Soil saturation, antecedent soil moisture, urban stormwater drainage capacity, levees/dams, and tidal surge are not currently modeled.
- Map displays **estimated susceptibility (0–1)** and top DEM flow-accumulation cells — **not** validated inundation polygons.
- Future validation should compare archived assessments against historical flood inventories (e.g., Dartmouth Flood Observatory, EM-DAT, national hydrological agency records) to calibrate weights and thresholds.

---

## 7. Running & Testing

```powershell
# Run the application
.\.venv\Scripts\streamlit.exe run streamlit_app.py

# Open in browser:
#   http://localhost:8501/forecast
#   http://localhost:8501/terrain_analysis
#   http://localhost:8501/flood_risk

# Run unit tests
.\.venv\Scripts\python.exe tests/test_terrain.py
.\.venv\Scripts\python.exe tests/test_flood_risk.py
```
