"""Unit tests for WeatherMind AI terrain math, tile naming, and validation."""

import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.terrain import (
    DEMDataError,
    bbox_from_center_radius,
    classify_slope_array,
    compute_elevation_summary,
    compute_slope_degrees,
    format_tile_name,
    get_intersecting_tiles,
    get_local_utm_epsg,
    validate_bbox,
)


def run_tests() -> None:
    # 1. Tile naming across all 4 hemispheres.
    assert format_tile_name(51, -1) == "Copernicus_DSM_COG_30_N51_00_W001_00_DEM"
    assert format_tile_name(19, 72) == "Copernicus_DSM_COG_30_N19_00_E072_00_DEM"
    assert format_tile_name(-34, 151) == "Copernicus_DSM_COG_30_S34_00_E151_00_DEM"
    assert format_tile_name(-24, -47) == "Copernicus_DSM_COG_30_S24_00_W047_00_DEM"

    # 2. Local UTM CRS selection (north & south hemispheres).
    assert get_local_utm_epsg(51.51, -0.13) == "EPSG:32630"
    assert get_local_utm_epsg(-33.87, 151.21) == "EPSG:32756"

    # 3. Intersecting tile lookup and bbox guard.
    london_bbox = bbox_from_center_radius(51.51, -0.13, 10)
    tiles = get_intersecting_tiles(london_bbox)
    assert "Copernicus_DSM_COG_30_N51_00_W001_00_DEM" in tiles
    try:
        validate_bbox((0.0, 0.0, 3.0, 3.0))
        raise AssertionError("Expected DEMDataError for oversized bbox")
    except DEMDataError:
        pass

    # 4. Exact slope math on flat surface (0 deg) and 45-degree ramp.
    flat = np.full((10, 10), 100.0)
    flat_slope = compute_slope_degrees(flat, dx_m=90.0, dy_m=90.0)
    assert np.allclose(flat_slope, 0.0)

    ramp_x = np.tile(np.arange(10, dtype=float) * 90.0, (10, 1))
    ramp_slope = compute_slope_degrees(ramp_x, dx_m=90.0, dy_m=90.0)
    assert np.allclose(ramp_slope, 45.0)

    # 5. Nodata (NaN) propagation.
    with_nan = ramp_x.copy()
    with_nan[5, 5] = np.nan
    nan_slope = compute_slope_degrees(with_nan, dx_m=90.0, dy_m=90.0)
    assert math.isnan(nan_slope[5, 5])

    # 6. Classification & elevation summary stats.
    sample_slopes = np.array([[0.5, 3.0], [10.0, 20.0], [35.0, np.nan]])
    classes_df = classify_slope_array(sample_slopes)
    assert abs(float(classes_df["area_pct"].sum()) - 100.0) < 0.05
    assert list(classes_df["pixel_count"]) == [1, 1, 1, 1, 1]

    elev_summary = compute_elevation_summary(np.array([[10.0, 20.0], [30.0, np.nan]]))
    assert elev_summary["min_m"] == 10.0
    assert elev_summary["max_m"] == 30.0
    assert elev_summary["mean_m"] == 20.0
    assert elev_summary["valid_pixels"] == 3
    assert elev_summary["nodata_pct"] == 25.0

    print("ALL_TERRAIN_UNIT_TESTS_PASSED")


def test_terrain_core_functions() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
