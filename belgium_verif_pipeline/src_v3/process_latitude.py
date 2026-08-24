from __future__ import annotations

import json

import numpy as np
import rasterio
from affine import Affine

from .plotting import plot_nan_mask, plot_raster_array
from .static_utils import load_grid, summary


def process_latitude(cfg, paths):
    """
    Reproduce the static 'latitude' field used by DiffScaler-main.

    Important:
    DiffScaler-main's latitude raster is not geographic latitude
    in degrees. It contains the EPSG:3035 Y-coordinate (northing)
    of every 2-km pixel center.

    For the original Italy grid:

        bounds:
            xmin = 3910000
            ymin = 1354000
            xmax = 5062000
            ymax = 2698000

        resolution:
            2000 m

    therefore the first-row Y center is:

        2698000 - 1000 = 2697000

    and the last-row Y center is:

        1354000 + 1000 = 1355000

    This reproduces the DiffScaler-main latitude field.
    """

    # ============================================================
    # Load high-resolution grid definition
    # ============================================================

    grid = load_grid(paths)["highres"]

    h = int(grid["height"])
    w = int(grid["width"])

    transform = Affine(
        *grid["transform"][:6]
    )

    # ============================================================
    # Generate pixel-centre Y coordinates
    #
    # transform:
    #
    # | pixel_width   0           xmin |
    # | 0            -pixel_h     ymax |
    #
    # Pixel-center northing:
    #
    # y(row) = ymax - (row + 0.5) * resolution
    # ============================================================

    resolution_y = abs(
        float(transform.e)
    )

    ymax = float(
        transform.f
    )

    y_centres = (
        ymax
        - (
            np.arange(
                h,
                dtype=np.float64,
            )
            + 0.5
        )
        * resolution_y
    )

    # Repeat each Y value across all columns.
    latitude = np.repeat(
        y_centres[:, None],
        w,
        axis=1,
    ).astype(
        np.float32
    )

    # ============================================================
    # Validation
    # ============================================================

    if latitude.shape != (h, w):
        raise ValueError(
            "Generated latitude field has wrong shape: "
            f"{latitude.shape}, expected {(h, w)}."
        )

    if not np.isfinite(latitude).all():
        raise ValueError(
            "Generated latitude field contains "
            "non-finite values."
        )

    # Extra consistency check against rasterio pixel centres.
    rows = np.arange(h)

    expected_y = (
        ymax
        - (
            rows.astype(np.float64)
            + 0.5
        )
        * resolution_y
    )

    actual_y = latitude[:, 0].astype(
        np.float64
    )

    if not np.allclose(
        actual_y,
        expected_y,
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError(
            "Latitude/Y-coordinate field does not match "
            "the high-resolution grid pixel centres."
        )

    # ============================================================
    # Save GeoTIFF
    # ============================================================

    paths.latitude_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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

        dst.write(
            latitude,
            1,
        )

    # ============================================================
    # Diagnostics
    # ============================================================

    print(
        "Latitude/Y-coordinate target shape:",
        latitude.shape,
    )

    print(
        "Latitude/Y-coordinate min/max:",
        float(latitude.min()),
        float(latitude.max()),
    )

    print(
        "Latitude/Y-coordinate mean/std:",
        float(latitude.mean()),
        float(latitude.std()),
    )

    print(
        "First row Y:",
        float(latitude[0, 0]),
    )

    print(
        "Last row Y:",
        float(latitude[-1, 0]),
    )

    # ============================================================
    # Diagnostic plots
    # ============================================================

    report_dir = (
        paths.reports_dir
        / "latitude"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_raster_array(
        latitude,
        report_dir
        / "latitude.png",
        (
            f"{cfg['domain']['name']} "
            "DiffScaler latitude static field "
            "(EPSG:3035 northing)"
        ),
    )

    plot_nan_mask(
        latitude,
        report_dir
        / "latitude_nan_mask.png",
        "Latitude static field NaN mask",
    )

    # ============================================================
    # Summary report
    # ============================================================

    report = summary(
        paths.latitude_file
    )

    report.update(
        {
            "representation":
                "EPSG:3035 pixel-centre northing",
            "units": "m",
            "shape": [
                h,
                w,
            ],
            "min": float(
                latitude.min()
            ),
            "max": float(
                latitude.max()
            ),
            "mean": float(
                latitude.mean()
            ),
            "std": float(
                latitude.std()
            ),
            "nan_count": int(
                np.isnan(
                    latitude
                ).sum()
            ),
            "first_pixel_center_y":
                float(
                    latitude[0, 0]
                ),
            "last_pixel_center_y":
                float(
                    latitude[-1, 0]
                ),
        }
    )

    (
        report_dir
        / "latitude_summary.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Saved latitude:",
        paths.latitude_file,
    )