import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from affine import Affine

from src_v2.common.raster import load_grid, raster_summary
from src_v2.common.validation import (
    validate_crs,
    validate_shape,
    validate_resolution,
    validate_finite,
)
from src_v2.common.plotting import plot_raster_array, plot_nan_mask


def run_process_dem(cfg):
    grid = load_grid(cfg)
    high = grid["highres"]

    out_file = (
        Path(cfg["paths"]["processed"])
        / cfg["outputs"]["static_dir"]
        / cfg["outputs"]["dem_tif"]
    )

    report_dir = Path(cfg["paths"]["reports"]) / "dem"
    report_dir.mkdir(parents=True, exist_ok=True)

    dst_height = high["height"]
    dst_width = high["width"]
    dst_crs = high["crs"]
    dst_transform = Affine(*high["transform"])

    dem_path = Path(cfg["paths"]["copernicus_dem"])

    dst = np.full((dst_height, dst_width), np.nan, dtype=np.float32)

    with rasterio.open(dem_path) as src:
        src_arr = src.read(1).astype(np.float32)

        src_nodata = src.nodata
        if src_nodata is not None:
            src_arr[src_arr == src_nodata] = np.nan

        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )

    validate_finite(dst, "DEM")
    validate_shape(dst.shape[0], dst.shape[1], cfg["highres"]["height"], cfg["highres"]["width"])

    profile = {
        "driver": "GTiff",
        "height": dst_height,
        "width": dst_width,
        "count": 1,
        "dtype": "float32",
        "crs": dst_crs,
        "transform": dst_transform,
        "nodata": None,
        "compress": "deflate",
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(out_file, "w", **profile) as dst_ds:
        dst_ds.write(dst, 1)

    summary = raster_summary(out_file)

    validate_crs(summary["crs"], cfg["target_crs"])
    validate_resolution(summary["resolution"], cfg["highres"]["resolution_m"])
    validate_shape(summary["height"], summary["width"], cfg["highres"]["height"], cfg["highres"]["width"])

    plot_raster_array(dst, report_dir / "dem_2km_epsg3035.png", title="Belgium DEM 2 km EPSG:3035")
    plot_nan_mask(dst, report_dir / "dem_nan_mask.png", title="DEM NaN mask")

    summary["min"] = float(np.nanmin(dst))
    summary["max"] = float(np.nanmax(dst))
    summary["mean"] = float(np.nanmean(dst))
    summary["nan_count"] = int(np.isnan(dst).sum())

    report_file = report_dir / "dem_summary.json"
    with open(report_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved DEM:", out_file)
    print("Saved DEM report:", report_file)