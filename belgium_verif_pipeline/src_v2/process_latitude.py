from __future__ import annotations

import json

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer

from .plotting import plot_nan_mask, plot_raster_array
from .static_utils import load_grid, summary


def process_latitude(cfg, paths):
    grid = load_grid(paths)["highres"]
    h, w = int(grid["height"]), int(grid["width"])
    transform = Affine(*grid["transform"][:6])

    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    _, latitude = Transformer.from_crs(
        grid["crs"], "EPSG:4326", always_xy=True
    ).transform(np.asarray(xs), np.asarray(ys))
    latitude = np.asarray(latitude, dtype=np.float32).reshape(h, w)

    if not np.isfinite(latitude).all():
        raise ValueError("Generated latitude field contains non-finite values.")

    with rasterio.open(
        paths.latitude_file,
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
        dst.write(latitude, 1)

    report_dir = paths.reports_dir / "latitude"
    plot_raster_array(
        latitude,
        report_dir / "latitude.png",
        f"{cfg['domain']['name']} latitude 2 km EPSG:3035",
    )
    plot_nan_mask(latitude, report_dir / "latitude_nan_mask.png", "Latitude NaN mask")

    report = summary(paths.latitude_file)
    report.update(
        min=float(latitude.min()),
        max=float(latitude.max()),
        mean=float(latitude.mean()),
        nan_count=int(np.isnan(latitude).sum()),
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "latitude_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved latitude:", paths.latitude_file)
