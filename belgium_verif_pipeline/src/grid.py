from __future__ import annotations
import json
import numpy as np
from affine import Affine
from pyproj import Transformer
from .paths import PipelinePaths

def create_grid(cfg: dict, paths: PipelinePaths):
    lon_min, lat_min, lon_max, lat_max = cfg["domain"]["bbox_wgs84"]
    target_crs = cfg["domain"]["target_crs"]
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    xs, ys = transformer.transform(
        [lon_min, lon_min, lon_max, lon_max],
        [lat_min, lat_max, lat_min, lat_max],
    )

    low_cfg = cfg["lowres"]
    low_res = float(low_cfg["resolution_m"])
    low_h, low_w = int(low_cfg["height"]), int(low_cfg["width"])
    xmin = np.floor(min(xs) / low_res) * low_res
    ymin = np.floor(min(ys) / low_res) * low_res
    xmax, ymax = xmin + low_w * low_res, ymin + low_h * low_res
    low_transform = Affine(low_res, 0, xmin, 0, -low_res, ymax)
    low = {
        "crs": target_crs, "resolution_m": low_res,
        "height": low_h, "width": low_w,
        "bounds": [float(xmin), float(ymin), float(xmax), float(ymax)],
        "transform": [float(value) for value in low_transform],
    }

    high_cfg = cfg["highres"]
    high_res = float(high_cfg["resolution_m"])
    high_h, high_w = int(high_cfg["height"]), int(high_cfg["width"])
    ratio = low_res / high_res
    if not np.isclose(ratio, round(ratio)):
        raise ValueError("Low-resolution spacing must be an integer multiple of high-resolution spacing.")
    ratio = int(round(ratio))
    if high_h != low_h * ratio or high_w != low_w * ratio:
        raise ValueError(f"Expected high-resolution shape {(low_h*ratio, low_w*ratio)}, got {(high_h, high_w)}.")
    high_transform = Affine(high_res, 0, xmin, 0, -high_res, ymax)
    high = {
        "crs": target_crs, "resolution_m": high_res,
        "height": high_h, "width": high_w,
        "bounds": low["bounds"],
        "transform": [float(value) for value in high_transform],
    }

    grid = {
        "project_name": cfg["project_name"],
        "bbox_wgs84": cfg["domain"]["bbox_wgs84"],
        "target_crs": target_crs,
        "lowres": low, "highres": high,
    }
    paths.grid_file.write_text(json.dumps(grid, indent=2), encoding="utf-8")
    print("Saved grid:", paths.grid_file)
    return paths.grid_file
