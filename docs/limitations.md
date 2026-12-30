# Known Limitations

## Rainfall Forecasting
- Trained on **8 representative cities** (`Delhi`, `London`, `New York`, `Tokyo`, `Singapore`, `Sydney`, `Cairo`, `São Paulo`). Do not treat predictions as globally generalized for unseen microclimates.
- Uses single-station daily lagged observations without satellite radar, upper-air soundings, or upwind spatial grids. Errors are materially larger on wet/storm days (`MAE 6.07 mm`) than dry days (`MAE 2.21 mm`).
- `precipitation_sum` includes melted snow in cold climates.
- Regression estimates expected rainfall **amount** (`mm/day`), not calibrated binary rain/no-rain probability.

## Terrain & Elevation (Copernicus DEM GLO-90)
- GLO-90 (~90 m horizontal spacing) is a **Digital Surface Model (DSM)**—elevations include buildings, bridges, and tree canopies rather than bare-earth DTM/LiDAR alone.
- Open-ocean 1°×1° tiles have no coverage (HTTP `404`) and are reported gracefully as unavailable.
- Low elevation or flat slope alone does **not** confirm flood risk.

## Hydrological Proxies
- DEM-derived D8 flow accumulation and Topographic Wetness Index (`TWI`) are **estimated terrain proxies**, computed on a downsampled (`≤ 120×120`) UTM grid without depression filling, culvert modeling, or 2D hydrodynamic routing.
- **GloFAS v4** river discharge operates on a coarse ~5 km global grid and may snap to a dry/off-channel cell near narrow rivers; cells with baseline mean `≤ 1.0 m³/s` are automatically excluded from scoring.

## Flood-Risk Assessment & Early Warnings
- The `0–100` score is a **preliminary weighted susceptibility index** using configurable engineering defaults—it is **not** a validated flood probability.
- No independent historical flood-inundation or damage-label dataset is currently bundled to calibrate risk thresholds.
- Soil moisture, urban stormwater drainage capacity, dams/levees, and coastal storm surge are not modeled.
- Live population/infrastructure exposure rasters are not bundled; exposure defaults to disabled (weight redistributed) unless manually set as a scenario.
- Alerts are **unofficial WeatherMind AI notices** and never replace IMD, NWS, or local emergency-management warnings.

## Deployment Considerations
- On ephemeral cloud filesystems (e.g., Streamlit Community Cloud), downloaded DEM tiles under `data/raw/dem/` are cleared on container restarts and re-downloaded transparently on demand.
- Open-Meteo enforces public rate limits on heavy batch historical requests.
