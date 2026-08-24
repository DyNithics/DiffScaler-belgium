from __future__ import annotations

import json
import math

from affine import Affine
from pyproj import Transformer

from .paths import PipelinePaths


# ============================================================
# DiffScaler / Tomasi reference lattice
#
# Recovered from the original DiffScaler-main Italy grid:
#
# outer bounds:
#   xmin = 3910000
#   ymin = 1354000
#   xmax = 5062000
#   ymax = 2698000
#
# low-res  = 16 km
# high-res = 2 km
#
# These anchors define the PHASE of the grid.
# Other domains (e.g. Belgium) should use the same lattice,
# but do NOT need to use the same Italy bounding box.
# ============================================================

DIFFSCALER_X_ANCHOR = 3_910_000.0
DIFFSCALER_Y_ANCHOR = 1_354_000.0


def next_multiple(value: int, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


def snap_down(value: float, anchor: float, spacing: float) -> float:
    """
    Snap downward to the nearest boundary belonging to

        anchor + n * spacing

    where n is an integer.
    """
    return anchor + math.floor(
        (value - anchor) / spacing
    ) * spacing


def snap_up(value: float, anchor: float, spacing: float) -> float:
    """
    Snap upward to the nearest boundary belonging to

        anchor + n * spacing

    where n is an integer.
    """
    return anchor + math.ceil(
        (value - anchor) / spacing
    ) * spacing


def _project_bbox_corners(bbox_wgs84, target_crs):
    lon_min, lat_min, lon_max, lat_max = map(float, bbox_wgs84)

    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError(
            f"Invalid bbox_wgs84: {bbox_wgs84}"
        )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        target_crs,
        always_xy=True,
    )

    xs, ys = transformer.transform(
        [lon_min, lon_min, lon_max, lon_max],
        [lat_min, lat_max, lat_min, lat_max],
    )

    return (
        min(xs),
        min(ys),
        max(xs),
        max(ys),
    )


def _bounds_to_wgs84(
    bounds,
    source_crs,
    padding_degrees: float,
):
    xmin, ymin, xmax, ymax = map(float, bounds)

    transformer = Transformer.from_crs(
        source_crs,
        "EPSG:4326",
        always_xy=True,
    )

    lon, lat = transformer.transform(
        [xmin, xmin, xmax, xmax],
        [ymin, ymax, ymin, ymax],
    )

    west = min(lon)
    east = max(lon)
    south = min(lat)
    north = max(lat)

    pad = float(padding_degrees)

    return {
        "west": west - pad,
        "south": south - pad,
        "east": east + pad,
        "north": north + pad,
        "cds_area_nwse": [
            north + pad,
            west - pad,
            south - pad,
            east + pad,
        ],
    }


def validate_model_grid(
    grid: dict,
    expected_ratio: int,
    lowres_multiple: int,
) -> None:

    low = grid["lowres"]
    high = grid["highres"]

    # --------------------------------------------------------
    # Low/high scaling
    # --------------------------------------------------------

    if high["height"] != low["height"] * expected_ratio:
        raise ValueError(
            "High/low height ratio is not model-compatible."
        )

    if high["width"] != low["width"] * expected_ratio:
        raise ValueError(
            "High/low width ratio is not model-compatible."
        )

    # --------------------------------------------------------
    # Model divisibility
    # --------------------------------------------------------

    if (
        low["height"] % lowres_multiple != 0
        or low["width"] % lowres_multiple != 0
    ):
        raise ValueError(
            f"Low-resolution shape must be divisible by "
            f"{lowres_multiple}: "
            f"got {(low['height'], low['width'])}."
        )

    high_multiple = expected_ratio * lowres_multiple

    if (
        high["height"] % high_multiple != 0
        or high["width"] % high_multiple != 0
    ):
        raise ValueError(
            f"High-resolution shape must be divisible by "
            f"{high_multiple}: "
            f"got {(high['height'], high['width'])}."
        )

    # --------------------------------------------------------
    # Same geographical domain
    # --------------------------------------------------------

    if high["bounds"] != low["bounds"]:
        raise ValueError(
            "Low- and high-resolution grids must have "
            "identical outer bounds."
        )

    if high["crs"] != low["crs"]:
        raise ValueError(
            "Low- and high-resolution grids must use "
            "the same CRS."
        )

    # --------------------------------------------------------
    # DiffScaler 16-km lattice alignment
    # --------------------------------------------------------

    xmin, ymin, xmax, ymax = low["bounds"]
    spacing = float(low["resolution_m"])

    for name, value, anchor in [
        ("xmin", xmin, DIFFSCALER_X_ANCHOR),
        ("xmax", xmax, DIFFSCALER_X_ANCHOR),
        ("ymin", ymin, DIFFSCALER_Y_ANCHOR),
        ("ymax", ymax, DIFFSCALER_Y_ANCHOR),
    ]:

        offset_cells = (value - anchor) / spacing

        if not math.isclose(
            offset_cells,
            round(offset_cells),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"{name}={value} is not aligned with "
                "the DiffScaler/Tomasi reference lattice."
            )


def create_grid(cfg: dict, paths: PipelinePaths):

    # ========================================================
    # Configuration
    # ========================================================

    bbox = cfg["domain"]["bbox_wgs84"]
    target_crs = str(cfg["domain"]["target_crs"])

    low_res = float(
        cfg["lowres"]["resolution_m"]
    )

    high_res = float(
        cfg["highres"]["resolution_m"]
    )

    expected_ratio = int(
        cfg["model_grid"]["expected_scale_factor"]
    )

    lowres_multiple = int(
        cfg["model_grid"]["lowres_multiple"]
    )

    grid_mode = cfg["model_grid"].get(
        "grid_mode",
        "diffscaler_reference",
    )

    # ========================================================
    # Basic resolution checks
    # ========================================================

    if not math.isclose(
        low_res / high_res,
        expected_ratio,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"Expected low/high resolution ratio "
            f"{expected_ratio}, "
            f"got {low_res / high_res}."
        )

    # The recovered reference lattice is specifically
    # DiffScaler's EPSG:3035 grid.
    if target_crs.upper() != "EPSG:3035":
        raise ValueError(
            "DiffScaler reference-grid alignment currently "
            "requires target_crs = EPSG:3035."
        )

    # ========================================================
    # Requested WGS84 bbox -> projected bbox
    # ========================================================

    (
        req_xmin,
        req_ymin,
        req_xmax,
        req_ymax,
    ) = _project_bbox_corners(
        bbox,
        target_crs,
    )

    # ========================================================
    # Select grid construction mode
    # ========================================================

    if grid_mode == "exact_projected_bounds":

        # ----------------------------------------------------
        # Intended mainly for strict reproduction of the
        # original DiffScaler Italy domain.
        # ----------------------------------------------------

        exact_bounds = cfg["model_grid"].get(
            "exact_projected_bounds"
        )

        if exact_bounds is None:
            raise ValueError(
                "grid_mode='exact_projected_bounds' requires "
                "model_grid.exact_projected_bounds."
            )

        (
            base_xmin,
            base_ymin,
            base_xmax,
            base_ymax,
        ) = map(float, exact_bounds)

    elif grid_mode == "diffscaler_reference":

        # ----------------------------------------------------
        # Snap OUTWARD to the same 16-km lattice used by
        # DiffScaler-main.
        #
        # IMPORTANT:
        # this replaces the old floor(x / resolution) logic,
        # which was aligned relative to zero.
        # ----------------------------------------------------

        base_xmin = snap_down(
            req_xmin,
            DIFFSCALER_X_ANCHOR,
            low_res,
        )

        base_xmax = snap_up(
            req_xmax,
            DIFFSCALER_X_ANCHOR,
            low_res,
        )

        base_ymin = snap_down(
            req_ymin,
            DIFFSCALER_Y_ANCHOR,
            low_res,
        )

        base_ymax = snap_up(
            req_ymax,
            DIFFSCALER_Y_ANCHOR,
            low_res,
        )

    else:
        raise ValueError(
            f"Unknown model_grid.grid_mode: {grid_mode}"
        )

    # ========================================================
    # Initial number of low-resolution cells
    # ========================================================

    base_w = int(
        round(
            (base_xmax - base_xmin)
            / low_res
        )
    )

    base_h = int(
        round(
            (base_ymax - base_ymin)
            / low_res
        )
    )

    # ========================================================
    # Enlarge to model-compatible number of low-res cells
    #
    # IMPORTANT:
    # enlargement is done by WHOLE 16-km cells after the grid
    # has already been snapped to the reference lattice.
    #
    # Therefore alignment is preserved.
    # ========================================================

    low_w = next_multiple(
        base_w,
        lowres_multiple,
    )

    low_h = next_multiple(
        base_h,
        lowres_multiple,
    )

    extra_w = low_w - base_w
    extra_h = low_h - base_h

    # Approximately symmetric enlargement
    left_cells = extra_w // 2
    right_cells = extra_w - left_cells

    bottom_cells = extra_h // 2
    top_cells = extra_h - bottom_cells

    xmin = (
        base_xmin
        - left_cells * low_res
    )

    xmax = (
        base_xmax
        + right_cells * low_res
    )

    ymin = (
        base_ymin
        - bottom_cells * low_res
    )

    ymax = (
        base_ymax
        + top_cells * low_res
    )

    # ========================================================
    # High-resolution dimensions
    # ========================================================

    high_w = low_w * expected_ratio
    high_h = low_h * expected_ratio

    # ========================================================
    # Raster transforms
    #
    # Raster origin = upper-left OUTER corner.
    #
    # Low-resolution first centre:
    #     xmin + 8000
    #     ymax - 8000
    #
    # High-resolution first centre:
    #     xmin + 1000
    #     ymax - 1000
    # ========================================================

    low_transform = Affine(
        low_res,
        0,
        xmin,
        0,
        -low_res,
        ymax,
    )

    high_transform = Affine(
        high_res,
        0,
        xmin,
        0,
        -high_res,
        ymax,
    )

    bounds = [
        float(xmin),
        float(ymin),
        float(xmax),
        float(ymax),
    ]

    # ========================================================
    # Low-resolution definition
    # ========================================================

    low = {
        "crs": target_crs,
        "resolution_m": low_res,
        "height": low_h,
        "width": low_w,
        "bounds": bounds,
        "transform": [
            float(value)
            for value in low_transform
        ],
        "first_pixel_center": [
            float(xmin + low_res / 2),
            float(ymax - low_res / 2),
        ],
    }

    # ========================================================
    # High-resolution definition
    # ========================================================

    high = {
        "crs": target_crs,
        "resolution_m": high_res,
        "height": high_h,
        "width": high_w,
        "bounds": bounds,
        "transform": [
            float(value)
            for value in high_transform
        ],
        "first_pixel_center": [
            float(xmin + high_res / 2),
            float(ymax - high_res / 2),
        ],
    }

    # ========================================================
    # Main grid-definition dictionary
    # ========================================================

    grid = {
        "project_name": cfg["project_name"],
        "domain_name": cfg["domain"]["name"],

        "bbox_wgs84_requested": list(
            map(float, bbox)
        ),

        "requested_bounds_projected": [
            float(req_xmin),
            float(req_ymin),
            float(req_xmax),
            float(req_ymax),
        ],

        "adjusted_bounds_projected": bounds,

        "target_crs": target_crs,

        "grid_alignment": {
            "type": "DiffScaler_Tomasi_reference_lattice",
            "grid_mode": grid_mode,
            "x_anchor": DIFFSCALER_X_ANCHOR,
            "y_anchor": DIFFSCALER_Y_ANCHOR,
            "lowres_spacing_m": low_res,
            "highres_spacing_m": high_res,
        },

        "model_constraints": {
            "expected_scale_factor": expected_ratio,
            "lowres_multiple": lowres_multiple,
            "highres_multiple": (
                expected_ratio
                * lowres_multiple
            ),
        },

        "source_download_bbox_wgs84":
            _bounds_to_wgs84(
                bounds,
                target_crs,
                cfg["model_grid"].get(
                    "source_padding_degrees",
                    0.5,
                ),
            ),

        "lowres": low,
        "highres": high,
    }

    # ========================================================
    # Validation
    # ========================================================

    validate_model_grid(
        grid,
        expected_ratio,
        lowres_multiple,
    )

    # ========================================================
    # Save grid definition
    # ========================================================

    paths.grid_file.write_text(
        json.dumps(
            grid,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # Diagnostics
    # ========================================================

    print("=" * 72)
    print(
        "DIFFSCALER / TOMASI REFERENCE-ALIGNED GRID"
    )
    print("=" * 72)

    print(
        "Domain                 :",
        cfg["domain"]["name"],
    )

    print(
        "Grid mode              :",
        grid_mode,
    )

    print(
        "Requested WGS84 bbox   :",
        bbox,
    )

    print(
        "Requested projected bbox:",
        [
            req_xmin,
            req_ymin,
            req_xmax,
            req_ymax,
        ],
    )

    print(
        "Adjusted projected bbox:",
        bounds,
    )

    print(
        "Low-res shape          :",
        (low_h, low_w),
        f"@ {low_res / 1000:g} km",
    )

    print(
        "High-res shape         :",
        (high_h, high_w),
        f"@ {high_res / 1000:g} km",
    )

    print(
        "Low-res first centre   :",
        low["first_pixel_center"],
    )

    print(
        "High-res first centre  :",
        high["first_pixel_center"],
    )

    print(
        "Scale factor           :",
        expected_ratio,
    )

    print(
        "Low-res multiple       :",
        lowres_multiple,
    )

    print(
        "High-res multiple      :",
        expected_ratio * lowres_multiple,
    )

    # Reference-lattice phase diagnostic
    x_phase = (
        (xmin - DIFFSCALER_X_ANCHOR)
        % low_res
    )

    y_phase = (
        (ymin - DIFFSCALER_Y_ANCHOR)
        % low_res
    )

    print(
        "16-km X phase error    :",
        x_phase,
    )

    print(
        "16-km Y phase error    :",
        y_phase,
    )

    print(
        "UNET/GAN/LDM grid check: PASS"
    )

    print(
        "Source download bbox   :",
        grid[
            "source_download_bbox_wgs84"
        ]["cds_area_nwse"],
    )

    print(
        "Saved grid             :",
        paths.grid_file,
    )

    print("=" * 72)

    return paths.grid_file