from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject

from .plotting import plot_nan_mask, plot_raster_array
from .static_utils import load_grid, summary


def process_dem(cfg, paths):
    grid = load_grid(paths)["highres"]
    source_path = Path(cfg["static_inputs"]["copernicus_dem"])
    h, w = int(grid["height"]), int(grid["width"])
    transform = Affine(*grid["transform"][:6])

    dem = np.full((h, w), np.nan, dtype=np.float32)

    with rasterio.open(source_path) as src:
        source = src.read(1).astype(np.float32)
        if src.nodata is not None:
            source[source == src.nodata] = np.nan

        reproject(
            source=source,
            destination=dem,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=grid["crs"],
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )

    finite = np.isfinite(dem)
    print("DEM target shape:", dem.shape)
    print("Finite pixels:", int(finite.sum()), "/", dem.size)
    print("NaN pixels:", int(np.isnan(dem).sum()))
    print("NaN fraction:", float(np.isnan(dem).mean()))
    if finite.any():
        print("Finite min/max:", float(np.nanmin(dem)), float(np.nanmax(dem)))

    if not finite.all():
        raise ValueError(
            "DEM does not fully cover the FINAL model-compatible grid. "
            "Use a larger source DEM or reduce/change the requested domain."
        )

    paths.dem_file.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        paths.dem_file,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs=grid["crs"],
        transform=transform,
        nodata=None,
        compress="deflate",
    ) as dst:
        dst.write(dem, 1)

    report_dir = paths.reports_dir / "dem"
    plot_raster_array(dem, report_dir / "dem.png", f"{cfg['domain']['name']} DEM 2 km EPSG:3035")
    plot_nan_mask(dem, report_dir / "dem_nan_mask.png", "DEM NaN mask")

    report = summary(paths.dem_file)
    report.update(
        min=float(dem.min()),
        max=float(dem.max()),
        mean=float(dem.mean()),
        nan_count=int(np.isnan(dem).sum()),
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "dem_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved DEM:", paths.dem_file)
