"""DEM-based terrain and elevation analysis engine (pure Python, no UI code).

Uses real Copernicus DEM GLO-90 (~90 m Digital Surface Model) Cloud-Optimized
GeoTIFF tiles hosted on AWS Open Data (free, no API key required).

Attribution:
    Contains modified Copernicus DEM GLO-90 data.
    Source: Copernicus DEM, European Space Agency (ESA).
"""

import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.errors import RasterioIOError
from rasterio.mask import mask as rio_mask
from rasterio.merge import merge as rio_merge
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import Point, box

from src.config import (
    COPERNICUS_DEM_BASE_URL,
    COPERNICUS_DEM_TIMEOUT_SECONDS,
    DEM_MAX_SPAN_DEG,
    DEM_MAX_TILES,
    DEM_PROCESSED_DIR,
    DEM_RAW_DIR,
    SLOPE_CLASS_BINS,
)

OUTPUT_NODATA = -9999.0


class DEMDataError(Exception):
    """Raised when Copernicus DEM retrieval, validation, or processing fails."""


def format_tile_name(lat_floor: int, lon_floor: int) -> str:
    """Return the official Copernicus DEM GLO-90 1°x1° tile identifier."""
    if not (-90 <= lat_floor <= 89) or not (-180 <= lon_floor <= 179):
        raise ValueError(f"Tile origin out of bounds: lat={lat_floor}, lon={lon_floor}")
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_30_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def build_tile_url(tile_name: str) -> str:
    """Return the AWS Open Data HTTPS URL for a Copernicus GLO-90 GeoTIFF tile."""
    return f"{COPERNICUS_DEM_BASE_URL}/{tile_name}/{tile_name}.tif"


def bbox_from_center_radius(
    lat: float,
    lon: float,
    radius_km: float,
) -> tuple[float, float, float, float]:
    """Compute a (west, south, east, north) EPSG:4326 bounding box around a point."""
    if not (-85.0 <= lat <= 85.0) or not (-180.0 <= lon <= 180.0):
        raise DEMDataError("Latitude must be in [-85, 85] and longitude in [-180, 180].")
    if radius_km <= 0:
        raise DEMDataError("Radius must be greater than 0 km.")

    delta_lat = radius_km / 111.32
    cos_lat = max(math.cos(math.radians(lat)), 0.1)
    delta_lon = radius_km / (111.32 * cos_lat)

    west = max(lon - delta_lon, -180.0)
    east = min(lon + delta_lon, 180.0)
    south = max(lat - delta_lat, -85.0)
    north = min(lat + delta_lat, 85.0)
    return (west, south, east, north)


def validate_bbox(bbox: tuple[float, float, float, float]) -> None:
    """Validate coordinate order and size limits to avoid huge raster downloads."""
    west, south, east, north = bbox
    if not (-180.0 <= west < east <= 180.0):
        raise DEMDataError("Invalid longitude bounds: ensure -180 <= west < east <= 180.")
    if not (-85.0 <= south < north <= 85.0):
        raise DEMDataError("Invalid latitude bounds: ensure -85 <= south < north <= 85.")
    if (east - west) > DEM_MAX_SPAN_DEG or (north - south) > DEM_MAX_SPAN_DEG:
        raise DEMDataError(
            f"Requested region is too large (max {DEM_MAX_SPAN_DEG:.2f}° × "
            f"{DEM_MAX_SPAN_DEG:.2f}°). Reduce the radius or bounding box."
        )


def get_intersecting_tiles(bbox: tuple[float, float, float, float]) -> list[str]:
    """List all 1°x1° Copernicus DEM tiles intersecting a geographic bbox."""
    validate_bbox(bbox)
    west, south, east, north = bbox
    eps = 1e-9
    lat_min = math.floor(south)
    lat_max = math.floor(north - eps)
    lon_min = math.floor(west)
    lon_max = math.floor(east - eps)

    tiles = [
        format_tile_name(lat_i, lon_i)
        for lat_i in range(lat_min, lat_max + 1)
        for lon_i in range(lon_min, lon_max + 1)
    ]
    if len(tiles) > DEM_MAX_TILES:
        raise DEMDataError(
            f"Requested region intersects {len(tiles)} DEM tiles (limit: {DEM_MAX_TILES})."
        )
    return tiles


def get_local_utm_epsg(lat: float, lon: float) -> str:
    """Determine the local UTM projected CRS (meter units) for a coordinate."""
    zone = int((lon + 180.0) / 6.0) + 1
    zone = max(1, min(60, zone))
    epsg_code = (32600 if lat >= 0 else 32700) + zone
    return f"EPSG:{epsg_code}"


def download_dem_tile(
    tile_name: str,
    cache_dir: Path = DEM_RAW_DIR,
    timeout: int = COPERNICUS_DEM_TIMEOUT_SECONDS,
) -> Path | None:
    """Download a Copernicus GLO-90 GeoTIFF tile if not cached.

    Returns ``None`` when the remote tile returns HTTP 404 (e.g., open ocean).
    Raises ``DEMDataError`` on network or server errors.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tile_path = cache_dir / f"{tile_name}.tif"
    if tile_path.exists() and tile_path.stat().st_size > 0:
        return tile_path

    url = build_tile_url(tile_name)
    try:
        response = requests.get(url, timeout=timeout, stream=True)
    except requests.exceptions.Timeout as exc:
        raise DEMDataError(
            f"Copernicus DEM download timed out after {timeout}s for {tile_name}."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise DEMDataError(
            f"Network error downloading Copernicus DEM tile {tile_name}: {exc}"
        ) from exc

    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise DEMDataError(
            f"Failed downloading {tile_name} (HTTP {response.status_code})."
        )

    tmp_path = tile_path.with_suffix(".tif.part")
    try:
        with tmp_path.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 128):
                if chunk:
                    fh.write(chunk)
        tmp_path.replace(tile_path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise DEMDataError(f"Could not write DEM tile {tile_name}: {exc}") from exc

    return tile_path


def compute_slope_degrees(
    elevation_m: np.ndarray,
    dx_m: float,
    dy_m: float,
) -> np.ndarray:
    """Compute terrain slope in degrees from a meter-projected elevation grid.

    Horizontal pixel sizes (``dx_m``, ``dy_m``) and vertical ``elevation_m``
    must all be in meters. NaN nodata values are preserved as NaN.
    """
    if dx_m <= 0 or dy_m <= 0:
        raise ValueError("Horizontal pixel sizes dx_m and dy_m must be positive meters.")
    arr = np.asarray(elevation_m, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) < 2:
        raise ValueError("Elevation array must be 2D with shape >= (2, 2).")

    dz_dy, dz_dx = np.gradient(arr, dy_m, dx_m)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)
    # Explicitly mask pixels whose own elevation is nodata (central differences skip center cell).
    slope_deg[~np.isfinite(arr)] = np.nan
    return slope_deg


def classify_slope_array(slope_deg: np.ndarray) -> pd.DataFrame:
    """Summarize percentage of valid pixels falling in each slope range."""
    valid = slope_deg[np.isfinite(slope_deg)]
    total = int(valid.size)
    rows: list[dict[str, Any]] = []
    for label, low, high in SLOPE_CLASS_BINS:
        if math.isinf(high):
            count = int(np.sum(valid >= low))
        else:
            count = int(np.sum((valid >= low) & (valid < high)))
        pct = round(100.0 * count / total, 2) if total > 0 else 0.0
        rows.append(
            {
                "slope_class": label,
                "min_deg": low,
                "max_deg": None if math.isinf(high) else high,
                "pixel_count": count,
                "area_pct": pct,
            }
        )
    return pd.DataFrame(rows)


def compute_elevation_summary(
    elevation_m: np.ndarray,
    low_lying_threshold_m: float | None = None,
) -> dict[str, Any]:
    """Compute elevation distribution stats and relative low-lying pixel share."""
    valid = elevation_m[np.isfinite(elevation_m)]
    if valid.size == 0:
        raise DEMDataError("No valid elevation pixels found in the selected region.")

    p10, p20, p50, p90 = np.percentile(valid, [10, 20, 50, 90])
    threshold = float(p20) if low_lying_threshold_m is None else float(low_lying_threshold_m)
    low_lying_pct = float(np.mean(valid <= threshold) * 100.0)

    return {
        "valid_pixels": int(valid.size),
        "total_pixels": int(elevation_m.size),
        "nodata_pct": round(100.0 * (1.0 - valid.size / elevation_m.size), 2),
        "min_m": round(float(np.min(valid)), 1),
        "max_m": round(float(np.max(valid)), 1),
        "mean_m": round(float(np.mean(valid)), 1),
        "median_m": round(float(p50), 1),
        "std_m": round(float(np.std(valid)), 1),
        "p10_m": round(float(p10), 1),
        "p20_m": round(float(p20), 1),
        "p90_m": round(float(p90), 1),
        "low_lying_threshold_m": round(threshold, 1),
        "low_lying_pct": round(low_lying_pct, 1),
    }


def _downsample_grid(
    arr: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    max_dim: int = 220,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Downsample a 2D raster strictly for fast interactive Plotly display."""
    rows, cols = arr.shape
    step_r = max(1, math.ceil(rows / max_dim))
    step_c = max(1, math.ceil(cols / max_dim))
    return arr[::step_r, ::step_c], lons[::step_c], lats[::step_r]


def _save_geotiff(
    out_path: Path,
    array: np.ndarray,
    transform: Any,
    crs: Any,
) -> Path:
    """Persist a single-band float32 GeoTIFF with explicit nodata value."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.where(np.isfinite(array), array, OUTPUT_NODATA).astype(np.float32)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=OUTPUT_NODATA,
        compress="deflate",
    ) as dst:
        dst.write(data, 1)
    return out_path


def _sample_point_elevation(
    elevation_m: np.ndarray,
    transform: Any,
    lat: float,
    lon: float,
) -> float | None:
    """Extract the elevation value (meters) at a specific lat/lon point."""
    try:
        row, col = rasterio.transform.rowcol(transform, lon, lat)
    except Exception:
        return None
    if 0 <= row < elevation_m.shape[0] and 0 <= col < elevation_m.shape[1]:
        val = float(elevation_m[row, col])
        return round(val, 1) if np.isfinite(val) else None
    return None


def analyze_region_terrain(
    bbox: tuple[float, float, float, float],
    center_lat: float | None = None,
    center_lon: float | None = None,
    region_label: str = "Selected region",
    raw_cache_dir: Path = DEM_RAW_DIR,
    processed_dir: Path = DEM_PROCESSED_DIR,
) -> dict[str, Any]:
    """Download, clip, reproject, and analyse Copernicus DEM GLO-90 terrain data."""
    validate_bbox(bbox)
    west, south, east, north = bbox
    if center_lat is None:
        center_lat = (south + north) / 2.0
    if center_lon is None:
        center_lon = (west + east) / 2.0

    tile_names = get_intersecting_tiles(bbox)
    tile_paths: list[Path] = []
    missing_tiles: list[str] = []

    for tile_name in tile_names:
        path = download_dem_tile(tile_name, cache_dir=raw_cache_dir)
        if path is None:
            missing_tiles.append(tile_name)
        else:
            tile_paths.append(path)

    if not tile_paths:
        raise DEMDataError(
            "No Copernicus DEM GLO-90 land coverage exists for the requested region "
            f"(missing tiles: {', '.join(missing_tiles)}). This may be open ocean."
        )

    # Read, merge (if multiple tiles), and clip in original geographic CRS (EPSG:4326).
    geom = [box(west, south, east, north)]
    datasets = []
    try:
        for p in tile_paths:
            try:
                datasets.append(rasterio.open(p))
            except RasterioIOError as exc:
                # Remove unreadable/corrupted cached tile so next run re-downloads cleanly.
                p.unlink(missing_ok=True)
                raise DEMDataError(
                    f"Cached DEM tile {p.name} appears corrupted and was cleared. "
                    "Please retry to re-download it."
                ) from exc

        src_crs = datasets[0].crs
        if len(datasets) == 1:
            clipped, clip_transform = rio_mask(
                datasets[0], geom, crop=True, nodata=OUTPUT_NODATA, filled=True
            )
            elev_4326 = clipped[0].astype(np.float64)
            src_nodata = datasets[0].nodata
        else:
            mosaic, mosaic_transform = rio_merge(datasets, nodata=OUTPUT_NODATA)
            src_nodata = OUTPUT_NODATA
            with rasterio.io.MemoryFile() as memfile:
                with memfile.open(
                    driver="GTiff",
                    height=mosaic.shape[1],
                    width=mosaic.shape[2],
                    count=1,
                    dtype=mosaic.dtype,
                    crs=src_crs,
                    transform=mosaic_transform,
                    nodata=OUTPUT_NODATA,
                ) as mem_ds:
                    mem_ds.write(mosaic)
                    clipped, clip_transform = rio_mask(
                        mem_ds, geom, crop=True, nodata=OUTPUT_NODATA, filled=True
                    )
            elev_4326 = clipped[0].astype(np.float64)
    except RasterioIOError as exc:
        raise DEMDataError(f"Failed reading Copernicus DEM raster: {exc}") from exc
    finally:
        for ds in datasets:
            ds.close()

    # Convert raster nodata values cleanly to NaN.
    elev_4326 = np.where(elev_4326 == OUTPUT_NODATA, np.nan, elev_4326)
    if src_nodata is not None and not np.isnan(src_nodata):
        elev_4326 = np.where(elev_4326 == src_nodata, np.nan, elev_4326)

    if np.count_nonzero(np.isfinite(elev_4326)) < 4:
        raise DEMDataError(
            "Selected bounding box contains insufficient valid DEM elevation pixels."
        )

    # Reproject to local UTM (meters) for physically accurate slope in degrees.
    utm_crs = get_local_utm_epsg(center_lat, center_lon)
    h_src, w_src = elev_4326.shape
    src_bounds = rasterio.transform.array_bounds(h_src, w_src, clip_transform)
    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs, utm_crs, w_src, h_src, *src_bounds
    )
    elev_utm = np.full((dst_height, dst_width), np.nan, dtype=np.float64)
    reproject(
        source=elev_4326,
        destination=elev_utm,
        src_transform=clip_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=utm_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    dx_m = abs(float(dst_transform.a))
    dy_m = abs(float(dst_transform.e))
    slope_utm = compute_slope_degrees(elev_utm, dx_m=dx_m, dy_m=dy_m)

    # Reproject slope back to EPSG:4326 grid for aligned lat/lon heatmap display.
    slope_4326 = np.full_like(elev_4326, np.nan, dtype=np.float64)
    reproject(
        source=slope_utm,
        destination=slope_4326,
        src_transform=dst_transform,
        src_crs=utm_crs,
        src_nodata=np.nan,
        dst_transform=clip_transform,
        dst_crs=src_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )

    # Coordinate axes (pixel centers) in EPSG:4326 for Plotly heatmaps.
    cols = np.arange(elev_4326.shape[1])
    rows = np.arange(elev_4326.shape[0])
    lons = clip_transform.c + (cols + 0.5) * clip_transform.a
    lats = clip_transform.f + (rows + 0.5) * clip_transform.e

    # Save full-resolution derived GeoTIFFs (elevation in EPSG:4326, slope in UTM).
    region_slug = f"{west:.3f}_{south:.3f}_{east:.3f}_{north:.3f}".replace("-", "m")
    elev_tif = _save_geotiff(
        processed_dir / f"elevation_{region_slug}.tif",
        elev_4326,
        clip_transform,
        src_crs,
    )
    slope_tif = _save_geotiff(
        processed_dir / f"slope_deg_{region_slug}.tif",
        slope_utm,
        dst_transform,
        utm_crs,
    )

    elev_summary = compute_elevation_summary(elev_4326)
    center_elev_m = _sample_point_elevation(elev_4326, clip_transform, center_lat, center_lon)
    slope_classes = classify_slope_array(slope_utm)
    valid_slope = slope_utm[np.isfinite(slope_utm)]
    slope_summary = {
        "min_deg": round(float(np.min(valid_slope)), 2) if valid_slope.size else None,
        "max_deg": round(float(np.max(valid_slope)), 2) if valid_slope.size else None,
        "mean_deg": round(float(np.mean(valid_slope)), 2) if valid_slope.size else None,
        "median_deg": round(float(np.median(valid_slope)), 2) if valid_slope.size else None,
    }

    # GeoPandas vector representation of the analyzed region & center point.
    region_gdf = gpd.GeoDataFrame(
        [
            {
                "region": region_label,
                "feature_type": "analysis_bbox",
                "center_lat": round(center_lat, 4),
                "center_lon": round(center_lon, 4),
                "min_elev_m": elev_summary["min_m"],
                "max_elev_m": elev_summary["max_m"],
                "mean_elev_m": elev_summary["mean_m"],
                "mean_slope_deg": slope_summary["mean_deg"],
                "utm_crs": utm_crs,
            },
            {
                "region": region_label,
                "feature_type": "center_point",
                "center_lat": round(center_lat, 4),
                "center_lon": round(center_lon, 4),
                "min_elev_m": center_elev_m,
                "max_elev_m": center_elev_m,
                "mean_elev_m": center_elev_m,
                "mean_slope_deg": slope_summary["mean_deg"],
                "utm_crs": utm_crs,
            },
        ],
        geometry=[box(west, south, east, north), Point(center_lon, center_lat)],
        crs="EPSG:4326",
    )

    elev_disp, lons_disp, lats_disp = _downsample_grid(elev_4326, lons, lats)
    slope_disp, _, _ = _downsample_grid(slope_4326, lons, lats)

    return {
        "region_label": region_label,
        "bbox": bbox,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "center_elevation_m": center_elev_m,
        "source_crs": str(src_crs),
        "projected_crs": utm_crs,
        "resolution_m": (round(dx_m, 1), round(dy_m, 1)),
        "tiles_used": [p.stem for p in tile_paths],
        "missing_tiles": missing_tiles,
        "elevation_summary": elev_summary,
        "slope_summary": slope_summary,
        "slope_classes": slope_classes,
        "region_gdf": region_gdf,
        "elevation_tif_path": str(elev_tif),
        "slope_tif_path": str(slope_tif),
        "display_elevation": elev_disp,
        "display_slope": slope_disp,
        "display_lons": lons_disp,
        "display_lats": lats_disp,
        "raw_valid_elevations": elev_4326[np.isfinite(elev_4326)],
    }
