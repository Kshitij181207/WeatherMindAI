"""DEM-derived hydrological proxy indicators (pure Python, no Streamlit code).

Computes estimated water-accumulation, local depression, D8 flow-accumulation
proxy, and Topographic Wetness Index (TWI) directly from cached Copernicus DEM
GLO-90 GeoTIFFs created by ``src.terrain``.

All outputs are explicitly tagged as ``COPERNICUS_DEM_DERIVED_ESTIMATE`` —
they are terrain-derived proxies, NOT observed river levels or gauge discharge.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import uniform_filter

from src.config import DATA_SOURCE_DEM_DERIVED
from src.terrain import compute_slope_degrees, get_local_utm_epsg

# D8 neighbor offsets: (row_offset, col_offset, distance_factor)
_D8_OFFSETS = (
    (-1, -1, math.sqrt(2)),
    (-1, 0, 1.0),
    (-1, 1, math.sqrt(2)),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (1, -1, math.sqrt(2)),
    (1, 0, 1.0),
    (1, 1, math.sqrt(2)),
)


def _compute_local_depression(elev_m: np.ndarray, window_px: int = 11) -> np.ndarray:
    """Compute (local neighborhood mean - pixel elevation) in meters.

    Positive values indicate cells lying lower than their surrounding terrain
    (potential local water-accumulation zones). Handles NaN cleanly.
    """
    valid_mask = np.isfinite(elev_m).astype(np.float64)
    filled = np.where(np.isfinite(elev_m), elev_m, 0.0)
    sum_vals = uniform_filter(filled, size=window_px, mode="nearest")
    sum_wts = uniform_filter(valid_mask, size=window_px, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        local_mean = sum_vals / sum_wts
    dep = local_mean - elev_m
    dep[~np.isfinite(elev_m)] = np.nan
    return dep


def _compute_d8_flow_accumulation(
    elev_m: np.ndarray,
    dx_m: float,
    dy_m: float,
) -> np.ndarray:
    """Estimate D8 steepest-descent flow accumulation (contributing cell count).

    Vectorizes steepest-descent neighbor selection in NumPy and routes flow
    monotonically from highest elevation to lowest without infinite loops.
    """
    rows, cols = elev_m.shape
    total_cells = rows * cols
    valid = np.isfinite(elev_m)
    acc_flat = np.where(valid, 1.0, np.nan).ravel()
    cell_step_m = (dx_m + dy_m) / 2.0

    # Vectorized steepest-descent receiver lookup (stores flat target index, or -1).
    best_drop = np.zeros((rows, cols), dtype=np.float64)
    receiver = np.full((rows, cols), -1, dtype=np.int64)
    row_grid, col_grid = np.indices((rows, cols))

    for dr, dc, dist_mult in _D8_OFFSETS:
        dist = cell_step_m * dist_mult
        r0 = max(0, -dr)
        r1 = rows - max(0, dr)
        c0 = max(0, -dc)
        c1 = cols - max(0, dc)

        src_z = elev_m[r0:r1, c0:c1]
        dst_z = elev_m[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        with np.errstate(invalid="ignore"):
            drop = (src_z - dst_z) / dist
            better = np.isfinite(src_z) & np.isfinite(dst_z) & (drop > best_drop[r0:r1, c0:c1])

        best_drop_view = best_drop[r0:r1, c0:c1]
        recv_view = receiver[r0:r1, c0:c1]
        target_flat = (row_grid[r0:r1, c0:c1] + dr) * cols + (col_grid[r0:r1, c0:c1] + dc)
        best_drop_view[better] = drop[better]
        recv_view[better] = target_flat[better]

    recv_flat = receiver.ravel()
    order = np.argsort(np.where(valid, elev_m, -1e9), axis=None)[::-1]
    for idx in order:
        if idx >= total_cells:
            continue
        tgt = recv_flat[idx]
        if tgt >= 0:
            acc_flat[tgt] += acc_flat[idx]

    return acc_flat.reshape((rows, cols))


def compute_dem_hydrology_from_geotiff(
    elevation_tif_path: str | Path,
    center_lat: float,
    center_lon: float,
    max_grid_dim: int = 120,
) -> dict[str, Any]:
    """Derive TWI, flow-accumulation, depression, and susceptibility grid from cached DEM."""
    tif_path = Path(elevation_tif_path)
    if not tif_path.exists():
        raise FileNotFoundError(f"Cached elevation GeoTIFF not found: {tif_path}")

    with rasterio.open(tif_path) as src:
        elev_4326 = src.read(1).astype(np.float64)
        nodata = src.nodata
        src_transform = src.transform
        src_crs = src.crs

    if nodata is not None and not np.isnan(nodata):
        elev_4326 = np.where(elev_4326 == nodata, np.nan, elev_4326)

    # Downsample slightly for fast pure-NumPy D8 routing while keeping true spacing.
    rows_s, cols_s = elev_4326.shape
    step_r = max(1, math.ceil(rows_s / max_grid_dim))
    step_c = max(1, math.ceil(cols_s / max_grid_dim))
    elev_sub = elev_4326[::step_r, ::step_c]
    sub_transform = src_transform @ rasterio.Affine.scale(step_c, step_r)

    # Reproject to local UTM (meters) for accurate TWI and flow routing.
    utm_crs = get_local_utm_epsg(center_lat, center_lon)
    bounds = rasterio.transform.array_bounds(elev_sub.shape[0], elev_sub.shape[1], sub_transform)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, utm_crs, elev_sub.shape[1], elev_sub.shape[0], *bounds
    )
    elev_utm = np.full((dst_h, dst_w), np.nan, dtype=np.float64)
    reproject(
        source=elev_sub,
        destination=elev_utm,
        src_transform=sub_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=utm_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    dx_m = abs(float(dst_transform.a))
    dy_m = abs(float(dst_transform.e))
    cell_area_m2 = dx_m * dy_m

    slope_deg = compute_slope_degrees(elev_utm, dx_m=dx_m, dy_m=dy_m)
    depression_m = _compute_local_depression(elev_utm, window_px=11)
    flow_acc_cells = _compute_d8_flow_accumulation(elev_utm, dx_m=dx_m, dy_m=dy_m)

    # Topographic Wetness Index proxy: ln(specific catchment area / tan(slope))
    tan_beta = np.maximum(np.tan(np.radians(slope_deg)), 0.005)
    specific_area = (flow_acc_cells * cell_area_m2) / max((dx_m + dy_m) / 2.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        twi = np.log(np.maximum(specific_area / tan_beta, 1.0))
    twi[~np.isfinite(elev_utm)] = np.nan

    # Project susceptibility layers back onto the EPSG:4326 display grid.
    twi_4326 = np.full_like(elev_sub, np.nan, dtype=np.float64)
    dep_4326 = np.full_like(elev_sub, np.nan, dtype=np.float64)
    acc_4326 = np.full_like(elev_sub, np.nan, dtype=np.float64)
    slope_4326 = np.full_like(elev_sub, np.nan, dtype=np.float64)

    for src_arr, dst_arr in (
        (twi, twi_4326),
        (depression_m, dep_4326),
        (flow_acc_cells, acc_4326),
        (slope_deg, slope_4326),
    ):
        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=dst_transform,
            src_crs=utm_crs,
            src_nodata=np.nan,
            dst_transform=sub_transform,
            dst_crs=src_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    valid_elev = elev_utm[np.isfinite(elev_utm)]
    valid_twi = twi[np.isfinite(twi)]
    valid_dep = depression_m[np.isfinite(depression_m)]
    valid_acc = flow_acc_cells[np.isfinite(flow_acc_cells)]

    if valid_elev.size == 0:
        raise ValueError("No valid DEM pixels available for hydrological analysis.")

    p20_elev = float(np.percentile(valid_elev, 20))
    min_elev = float(np.min(valid_elev))
    elev_span = max(float(np.max(valid_elev)) - min_elev, 1.0)
    low_lying_pct = float(np.mean(valid_elev <= min(min_elev + 5.0, p20_elev)) * 100.0)
    depression_pct = float(np.mean(valid_dep > 1.5) * 100.0) if valid_dep.size else 0.0
    twi_mean = float(np.mean(valid_twi)) if valid_twi.size else 0.0
    twi_p90 = float(np.percentile(valid_twi, 90)) if valid_twi.size else 0.0
    # High flow-accumulation cells (contributing >= 15 upslope cells).
    high_acc_threshold = 15.0
    high_acc_pct = float(np.mean(valid_acc >= high_acc_threshold) * 100.0) if valid_acc.size else 0.0

    # Combined relative terrain/hydrology susceptibility surface [0, 1] for mapping.
    elev_norm = 1.0 - np.clip((elev_sub - min_elev) / elev_span, 0.0, 1.0)
    slope_norm = 1.0 - np.clip(slope_4326 / 15.0, 0.0, 1.0)
    twi_norm = np.clip((twi_4326 - 5.0) / 9.0, 0.0, 1.0)
    susceptibility = 0.35 * elev_norm + 0.30 * slope_norm + 0.35 * twi_norm
    susceptibility[~np.isfinite(elev_sub)] = np.nan

    # Drainage channel mask (top 5% of D8 flow accumulation cells).
    chan_thresh = float(np.percentile(valid_acc, 95)) if valid_acc.size else high_acc_threshold
    drainage_mask = acc_4326 >= max(chan_thresh, high_acc_threshold)

    cols = np.arange(elev_sub.shape[1])
    rows = np.arange(elev_sub.shape[0])
    lons = sub_transform.c + (cols + 0.5) * sub_transform.a
    lats = sub_transform.f + (rows + 0.5) * sub_transform.e

    return {
        "data_source": DATA_SOURCE_DEM_DERIVED,
        "projected_crs": utm_crs,
        "analysis_cell_m": (round(dx_m, 1), round(dy_m, 1)),
        "grid_shape": elev_sub.shape,
        "summary": {
            "twi_mean": round(twi_mean, 2),
            "twi_p90": round(twi_p90, 2),
            "max_flow_acc_cells": int(np.max(valid_acc)) if valid_acc.size else 0,
            "high_accumulation_pct": round(high_acc_pct, 2),
            "depression_pct": round(depression_pct, 2),
            "low_lying_pct": round(low_lying_pct, 2),
        },
        "susceptibility_grid": susceptibility,
        "drainage_mask": drainage_mask,
        "display_lons": lons,
        "display_lats": lats,
    }
