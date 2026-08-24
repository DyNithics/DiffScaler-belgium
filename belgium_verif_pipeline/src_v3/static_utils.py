from __future__ import annotations

import json

import numpy as np
import rasterio


def load_grid(paths):
    if not paths.grid_file.is_file():
        raise FileNotFoundError(f"Grid definition not found: {paths.grid_file}")
    return json.loads(paths.grid_file.read_text(encoding="utf-8"))


def summary(path):
    with rasterio.open(path) as src:
        return {
            "path": str(path),
            "crs": str(src.crs),
            "height": src.height,
            "width": src.width,
            "bands": src.count,
            "resolution": [float(src.res[0]), float(src.res[1])],
            "bounds": [
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            ],
            "dtype": src.dtypes[0],
        }


def validate(path, paths, bands):
    grid = load_grid(paths)["highres"]
    expected_shape = (int(grid["height"]), int(grid["width"]))
    expected_res = float(grid["resolution_m"])
    expected_bounds = np.asarray(grid["bounds"], dtype=float)

    info = summary(path)

    if info["crs"] != str(grid["crs"]):
        raise ValueError(f"CRS mismatch: {path}: {info['crs']} != {grid['crs']}")
    if (info["height"], info["width"]) != expected_shape:
        raise ValueError(
            f"Shape mismatch: {path}: {(info['height'], info['width'])} != {expected_shape}"
        )
    if not np.allclose(info["resolution"], [expected_res, expected_res]):
        raise ValueError(f"Resolution mismatch: {path}: {info['resolution']}")
    if not np.allclose(info["bounds"], expected_bounds):
        raise ValueError(f"Bounds mismatch: {path}: {info['bounds']} != {list(expected_bounds)}")
    if info["bands"] != bands:
        raise ValueError(f"Band mismatch: {path}: {info['bands']} != {bands}")

    with rasterio.open(path) as src:
        data = src.read().astype(float)
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite values: {path}")

    return info
