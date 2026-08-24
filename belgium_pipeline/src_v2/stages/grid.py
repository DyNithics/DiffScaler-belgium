import json

import numpy as np
from affine import Affine
from pyproj import Transformer

from src_v2.common.config import metadata_path


def make_lowres_grid_from_bbox(
    bbox_wgs84,
    target_crs,
    resolution_m,
    height,
    width,
):
    """
    Create the master low-resolution grid from the WGS84 bounding box.

    The projected lower-left extent is snapped to the low-resolution
    grid. All other grids must subsequently be derived from this grid.
    """
    lon_min, lat_min, lon_max, lat_max = bbox_wgs84

    transformer = Transformer.from_crs(
        "EPSG:4326",
        target_crs,
        always_xy=True,
    )

    xs, ys = transformer.transform(
        [lon_min, lon_min, lon_max, lon_max],
        [lat_min, lat_max, lat_min, lat_max],
    )

    # Snap only the master low-resolution grid.
    xmin = np.floor(min(xs) / resolution_m) * resolution_m
    ymin = np.floor(min(ys) / resolution_m) * resolution_m

    xmax = xmin + width * resolution_m
    ymax = ymin + height * resolution_m

    transform = Affine(
        resolution_m,
        0,
        xmin,
        0,
        -resolution_m,
        ymax,
    )

    return {
        "crs": target_crs,
        "resolution_m": resolution_m,
        "height": height,
        "width": width,
        "bounds": [
            float(xmin),
            float(ymin),
            float(xmax),
            float(ymax),
        ],
        "transform": [float(v) for v in list(transform)],
    }


def make_highres_grid_from_lowres(
    low_grid,
    resolution_m,
    height,
    width,
):
    """
    Derive the high-resolution grid from the master low-resolution grid.

    This guarantees that low- and high-resolution data have exactly
    the same outer geographical bounds and that each low-resolution
    cell corresponds to an integer block of high-resolution cells.
    """
    low_resolution = float(low_grid["resolution_m"])
    high_resolution = float(resolution_m)

    ratio_float = low_resolution / high_resolution
    ratio = int(round(ratio_float))

    if not np.isclose(ratio_float, ratio):
        raise ValueError(
            "The low-resolution grid must be an integer multiple of "
            "the high-resolution grid. "
            f"Received {low_resolution} / {high_resolution} "
            f"= {ratio_float}."
        )

    expected_height = int(low_grid["height"]) * ratio
    expected_width = int(low_grid["width"]) * ratio

    if height != expected_height or width != expected_width:
        raise ValueError(
            "High-resolution dimensions are inconsistent with the "
            "low-resolution grid.\n"
            f"Expected: height={expected_height}, width={expected_width}\n"
            f"Received: height={height}, width={width}"
        )

    xmin, ymin, xmax, ymax = low_grid["bounds"]

    calculated_xmax = xmin + width * high_resolution
    calculated_ymax = ymin + height * high_resolution

    if not np.allclose(
        [calculated_xmax, calculated_ymax],
        [xmax, ymax],
    ):
        raise ValueError(
            "The high-resolution dimensions do not reproduce the "
            "low-resolution bounds.\n"
            f"Low-resolution upper bounds: {(xmax, ymax)}\n"
            f"Calculated high-resolution upper bounds: "
            f"{(calculated_xmax, calculated_ymax)}"
        )

    transform = Affine(
        high_resolution,
        0,
        xmin,
        0,
        -high_resolution,
        ymax,
    )

    return {
        "crs": low_grid["crs"],
        "resolution_m": resolution_m,
        "height": height,
        "width": width,
        "bounds": [
            float(xmin),
            float(ymin),
            float(xmax),
            float(ymax),
        ],
        "transform": [float(v) for v in list(transform)],
    }


def validate_nested_grids(low, high):
    """Validate that the two grids are exactly nested."""
    low_bounds = np.asarray(low["bounds"], dtype=float)
    high_bounds = np.asarray(high["bounds"], dtype=float)

    if not np.allclose(low_bounds, high_bounds):
        raise ValueError(
            "Low- and high-resolution bounds differ.\n"
            f"Low:  {low_bounds}\n"
            f"High: {high_bounds}"
        )

    ratio_float = (
        float(low["resolution_m"])
        / float(high["resolution_m"])
    )
    ratio = int(round(ratio_float))

    if not np.isclose(ratio_float, ratio):
        raise ValueError(
            f"Resolution ratio is not an integer: {ratio_float}"
        )

    if high["height"] != low["height"] * ratio:
        raise ValueError(
            "High-resolution height is not correctly nested."
        )

    if high["width"] != low["width"] * ratio:
        raise ValueError(
            "High-resolution width is not correctly nested."
        )

    low_transform = Affine(*low["transform"][:6])
    high_transform = Affine(*high["transform"][:6])

    if not np.isclose(low_transform.c, high_transform.c):
        raise ValueError("The western grid origins differ.")

    if not np.isclose(low_transform.f, high_transform.f):
        raise ValueError("The northern grid origins differ.")

    print("Grid nesting validation passed.")
    print(f"Resolution ratio: {ratio}")
    print(f"Common bounds: {low_bounds.tolist()}")


def run_grid(cfg):
    # First create the low-resolution master grid.
    low = make_lowres_grid_from_bbox(
        cfg["bbox_wgs84"],
        cfg["target_crs"],
        cfg["lowres"]["resolution_m"],
        cfg["lowres"]["height"],
        cfg["lowres"]["width"],
    )

    # Derive the high-resolution grid from the low-resolution grid.
    # Do not snap it independently to the WGS84 bounding box.
    high = make_highres_grid_from_lowres(
        low,
        cfg["highres"]["resolution_m"],
        cfg["highres"]["height"],
        cfg["highres"]["width"],
    )

    validate_nested_grids(low, high)

    grid = {
        "project_name": cfg["project_name"],
        "bbox_wgs84": cfg["bbox_wgs84"],
        "target_crs": cfg["target_crs"],
        "highres": high,
        "lowres": low,
    }

    out_file = metadata_path(
        cfg,
        cfg["outputs"]["grid_json"],
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w") as f:
        json.dump(grid, f, indent=2)

    print("Saved grid:", out_file)
    print("High-res:", high)
    print("Low-res:", low)

# import json
# import numpy as np
# from pyproj import Transformer
# from affine import Affine
# from src_v2.common.config import metadata_path


# def make_grid_from_bbox(bbox_wgs84, target_crs, resolution_m, height, width):
#     lon_min, lat_min, lon_max, lat_max = bbox_wgs84

#     transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)

#     xs, ys = transformer.transform(
#         [lon_min, lon_min, lon_max, lon_max],
#         [lat_min, lat_max, lat_min, lat_max],
#     )

#     xmin = np.floor(min(xs) / resolution_m) * resolution_m
#     ymin = np.floor(min(ys) / resolution_m) * resolution_m

#     xmax = xmin + width * resolution_m
#     ymax = ymin + height * resolution_m

#     transform = Affine(resolution_m, 0, xmin, 0, -resolution_m, ymax)

#     return {
#         "crs": target_crs,
#         "resolution_m": resolution_m,
#         "height": height,
#         "width": width,
#         "bounds": [float(xmin), float(ymin), float(xmax), float(ymax)],
#         "transform": [float(v) for v in list(transform)],
#     }


# def run_grid(cfg):
#     high = make_grid_from_bbox(
#         cfg["bbox_wgs84"],
#         cfg["target_crs"],
#         cfg["highres"]["resolution_m"],
#         cfg["highres"]["height"],
#         cfg["highres"]["width"],
#     )

#     low = make_grid_from_bbox(
#         cfg["bbox_wgs84"],
#         cfg["target_crs"],
#         cfg["lowres"]["resolution_m"],
#         cfg["lowres"]["height"],
#         cfg["lowres"]["width"],
#     )

#     grid = {
#         "project_name": cfg["project_name"],
#         "bbox_wgs84": cfg["bbox_wgs84"],
#         "target_crs": cfg["target_crs"],
#         "highres": high,
#         "lowres": low,
#     }

#     out_file = metadata_path(cfg, cfg["outputs"]["grid_json"])
#     out_file.parent.mkdir(parents=True, exist_ok=True)

#     with open(out_file, "w") as f:
#         json.dump(grid, f, indent=2)

#     print("Saved grid:", out_file)
#     print("High-res:", high)
#     print("Low-res:", low)

