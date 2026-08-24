from __future__ import annotations

import json
import math

from affine import Affine
from pyproj import Transformer

from .paths import PipelinePaths


def next_multiple(value: int, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


def _project_bbox_corners(bbox_wgs84, target_crs):
    lon_min, lat_min, lon_max, lat_max = map(float, bbox_wgs84)
    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError(f"Invalid bbox_wgs84: {bbox_wgs84}")

    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    xs, ys = transformer.transform(
        [lon_min, lon_min, lon_max, lon_max],
        [lat_min, lat_max, lat_min, lat_max],
    )
    return min(xs), min(ys), max(xs), max(ys)


def _bounds_to_wgs84(bounds, source_crs, padding_degrees: float):
    xmin, ymin, xmax, ymax = map(float, bounds)
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(
        [xmin, xmin, xmax, xmax],
        [ymin, ymax, ymin, ymax],
    )
    west, east = min(lon), max(lon)
    south, north = min(lat), max(lat)
    pad = float(padding_degrees)
    return {
        "west": west - pad,
        "south": south - pad,
        "east": east + pad,
        "north": north + pad,
        "cds_area_nwse": [north + pad, west - pad, south - pad, east + pad],
    }


def validate_model_grid(grid: dict, expected_ratio: int, lowres_multiple: int) -> None:
    low = grid["lowres"]
    high = grid["highres"]

    if high["height"] != low["height"] * expected_ratio:
        raise ValueError("High/low height ratio is not model-compatible.")
    if high["width"] != low["width"] * expected_ratio:
        raise ValueError("High/low width ratio is not model-compatible.")
    if low["height"] % lowres_multiple != 0 or low["width"] % lowres_multiple != 0:
        raise ValueError(
            f"Low-resolution shape must be divisible by {lowres_multiple}: "
            f"got {(low['height'], low['width'])}."
        )
    if high["bounds"] != low["bounds"]:
        raise ValueError("Low- and high-resolution grids must have identical outer bounds.")
    if high["crs"] != low["crs"]:
        raise ValueError("Low- and high-resolution grids must use the same CRS.")

    high_multiple = expected_ratio * lowres_multiple
    if high["height"] % high_multiple != 0 or high["width"] % high_multiple != 0:
        raise ValueError(
            f"High-resolution shape must be divisible by {high_multiple}: "
            f"got {(high['height'], high['width'])}."
        )


def create_grid(cfg: dict, paths: PipelinePaths):
    bbox = cfg["domain"]["bbox_wgs84"]
    target_crs = str(cfg["domain"]["target_crs"])
    low_res = float(cfg["lowres"]["resolution_m"])
    high_res = float(cfg["highres"]["resolution_m"])
    expected_ratio = int(cfg["model_grid"]["expected_scale_factor"])
    lowres_multiple = int(cfg["model_grid"]["lowres_multiple"])

    if not math.isclose(low_res / high_res, expected_ratio, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Expected low/high resolution ratio {expected_ratio}, "
            f"got {low_res/high_res}."
        )

    req_xmin, req_ymin, req_xmax, req_ymax = _project_bbox_corners(bbox, target_crs)

    # First snap the requested projected rectangle outward to the low-res grid.
    base_xmin = math.floor(req_xmin / low_res) * low_res
    base_ymin = math.floor(req_ymin / low_res) * low_res
    base_xmax = math.ceil(req_xmax / low_res) * low_res
    base_ymax = math.ceil(req_ymax / low_res) * low_res

    base_w = int(round((base_xmax - base_xmin) / low_res))
    base_h = int(round((base_ymax - base_ymin) / low_res))

    # Then enlarge the number of low-res cells to a conservative model-safe multiple.
    low_w = next_multiple(base_w, lowres_multiple)
    low_h = next_multiple(base_h, lowres_multiple)

    extra_w = low_w - base_w
    extra_h = low_h - base_h

    # Distribute extra cells approximately symmetrically while keeping grid alignment.
    left_cells = extra_w // 2
    right_cells = extra_w - left_cells
    bottom_cells = extra_h // 2
    top_cells = extra_h - bottom_cells

    xmin = base_xmin - left_cells * low_res
    xmax = base_xmax + right_cells * low_res
    ymin = base_ymin - bottom_cells * low_res
    ymax = base_ymax + top_cells * low_res

    high_w = low_w * expected_ratio
    high_h = low_h * expected_ratio

    low_transform = Affine(low_res, 0, xmin, 0, -low_res, ymax)
    high_transform = Affine(high_res, 0, xmin, 0, -high_res, ymax)

    bounds = [float(xmin), float(ymin), float(xmax), float(ymax)]

    low = {
        "crs": target_crs,
        "resolution_m": low_res,
        "height": low_h,
        "width": low_w,
        "bounds": bounds,
        "transform": [float(value) for value in low_transform],
    }
    high = {
        "crs": target_crs,
        "resolution_m": high_res,
        "height": high_h,
        "width": high_w,
        "bounds": bounds,
        "transform": [float(value) for value in high_transform],
    }

    grid = {
        "project_name": cfg["project_name"],
        "domain_name": cfg["domain"]["name"],
        "bbox_wgs84_requested": list(map(float, bbox)),
        "requested_bounds_projected": [req_xmin, req_ymin, req_xmax, req_ymax],
        "adjusted_bounds_projected": bounds,
        "target_crs": target_crs,
        "model_constraints": {
            "expected_scale_factor": expected_ratio,
            "lowres_multiple": lowres_multiple,
            "highres_multiple": expected_ratio * lowres_multiple,
        },
        "source_download_bbox_wgs84": _bounds_to_wgs84(
            bounds,
            target_crs,
            cfg["model_grid"].get("source_padding_degrees", 0.5),
        ),
        "lowres": low,
        "highres": high,
    }

    validate_model_grid(grid, expected_ratio, lowres_multiple)

    paths.grid_file.write_text(json.dumps(grid, indent=2), encoding="utf-8")

    print("=" * 72)
    print("DIFFSCALER MODEL-COMPATIBLE GRID")
    print("=" * 72)
    print("Domain                 :", cfg["domain"]["name"])
    print("Requested WGS84 bbox   :", bbox)
    print("Adjusted projected bbox:", bounds)
    print("Low-res shape          :", (low_h, low_w), f"@ {low_res/1000:g} km")
    print("High-res shape         :", (high_h, high_w), f"@ {high_res/1000:g} km")
    print("Scale factor           :", expected_ratio)
    print("Low-res multiple       :", lowres_multiple)
    print("High-res multiple      :", expected_ratio * lowres_multiple)
    print("UNET/GAN/LDM grid check: PASS")
    print("Source download bbox   :", grid["source_download_bbox_wgs84"]["cds_area_nwse"])
    print("Saved grid             :", paths.grid_file)
    print("=" * 72)

    return paths.grid_file
