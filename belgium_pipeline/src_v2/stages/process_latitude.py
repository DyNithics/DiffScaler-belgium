import json
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer

from src_v2.common.raster import load_grid, raster_summary
from src_v2.common.validation import (
    validate_crs,
    validate_shape,
    validate_resolution,
    validate_finite,
)
from src_v2.common.plotting import plot_raster_array, plot_nan_mask


def run_process_latitude(cfg):
    grid = load_grid(cfg)
    high = grid["highres"]

    out_file = (
        Path(cfg["paths"]["processed"])
        / cfg["outputs"]["static_dir"]
        / cfg["outputs"]["latitude_tif"]
    )

    report_dir = Path(cfg["paths"]["reports"]) / "latitude"
    report_dir.mkdir(parents=True, exist_ok=True)

    height = high["height"]
    width = high["width"]
    crs = high["crs"]
    transform = Affine(*high["transform"])

    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")

    xs = np.asarray(xs)
    ys = np.asarray(ys)

    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(xs, ys)

    lat = np.asarray(lat, dtype=np.float32).reshape(height, width)

    validate_finite(lat, "latitude")
    validate_shape(lat.shape[0], lat.shape[1], cfg["highres"]["height"], cfg["highres"]["width"])

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": None,
        "compress": "deflate",
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(out_file, "w", **profile) as dst:
        dst.write(lat, 1)

    summary = raster_summary(out_file)

    validate_crs(summary["crs"], cfg["target_crs"])
    validate_resolution(summary["resolution"], cfg["highres"]["resolution_m"])
    validate_shape(summary["height"], summary["width"], cfg["highres"]["height"], cfg["highres"]["width"])

    summary["min"] = float(np.nanmin(lat))
    summary["max"] = float(np.nanmax(lat))
    summary["mean"] = float(np.nanmean(lat))
    summary["nan_count"] = int(np.isnan(lat).sum())

    plot_raster_array(
        lat,
        report_dir / "latitude_2km_epsg3035.png",
        title="Belgium latitude 2 km EPSG:3035",
    )
    plot_nan_mask(
        lat,
        report_dir / "latitude_nan_mask.png",
        title="Latitude NaN mask",
    )

    report_file = report_dir / "latitude_summary.json"
    with open(report_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved latitude raster:", out_file)
    print("Saved latitude report:", report_file)