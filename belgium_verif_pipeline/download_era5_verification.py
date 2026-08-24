#!/usr/bin/env python3
"""
Download the complete 2025 DiffScaler Belgium verification selection
into two GRIB files:

1. One ERA5 single-level GRIB
2. One ERA5 850 hPa pressure-level GRIB

Selected timestamps:
    Months: January through December
    Days:   07, 14, 21, 28
    Hours:  00, 03, 06, 09, 12, 15, 18, 21 UTC

Total timestamps:
    12 months × 4 days × 8 hours = 384
"""

from __future__ import annotations

from pathlib import Path

import cdsapi


YEAR = "2014"

MONTHS = [
    "12",
]

DAYS = [
    "28",
]

HOURS = [
    "00:00",
    "03:00",
    "06:00",
    "09:00",
    "12:00",
    "15:00",
    "18:00",
    "21:00",
]

# CDS area order:
# north, west, south, east
# BELGIUM_AREA = [
#     53.0,  # north
#     0.5,   # west
#     48.0,  # south
#     8.0,   # east
# ]
BELGIUM_AREA = [
    50.0,  # north
    3.0,   # west
    32.0,  # south
    24.0,   # east
]

ERA5_SINGLE_LEVEL_VARIABLES = [
    "mean_sea_level_pressure",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "snow_depth",
    "10m_v_component_of_wind",
    "sea_surface_temperature",
    "surface_solar_radiation_downwards",
    "total_precipitation",
]

ERA5_PRESSURE_LEVEL_VARIABLES = [
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]

OUTPUT_DIRECTORY = Path(
    "verification_data_2014"
)

SINGLE_LEVEL_OUTPUT = OUTPUT_DIRECTORY / (
    "ERA5_single_levels_italy_28122014.grib"
)

PRESSURE_LEVEL_OUTPUT = OUTPUT_DIRECTORY / (
    "ERA5_pressure_850_italy_28122014.grib"
)


def file_is_valid(path: Path) -> bool:
    """Return True when a non-empty output file already exists."""

    return path.exists() and path.stat().st_size > 0


def download_single_levels(client: cdsapi.Client) -> None:
    """Download all selected ERA5 single-level data into one GRIB."""

    if file_is_valid(SINGLE_LEVEL_OUTPUT):
        print(f"Skipping existing file: {SINGLE_LEVEL_OUTPUT}")
        return

    request = {
        "product_type": ["reanalysis"],
        "variable": ERA5_SINGLE_LEVEL_VARIABLES,
        "year": [YEAR],
        "month": MONTHS,
        "day": DAYS,
        "time": HOURS,
        "data_format": "grib",
        "download_format": "unarchived",
        "area": BELGIUM_AREA,
    }

    print("=" * 72)
    print("Downloading ERA5 single-level data")
    print("=" * 72)
    print(f"Output     : {SINGLE_LEVEL_OUTPUT}")
    print(f"Months    : {len(MONTHS)}")
    print(f"Days/month: {len(DAYS)}")
    print(f"Hours/day : {len(HOURS)}")
    print(f"Timestamps: {len(MONTHS) * len(DAYS) * len(HOURS)}")

    client.retrieve(
        "reanalysis-era5-single-levels",
        request,
        str(SINGLE_LEVEL_OUTPUT),
    )

    if not file_is_valid(SINGLE_LEVEL_OUTPUT):
        raise RuntimeError(
            f"ERA5 single-level download failed: "
            f"{SINGLE_LEVEL_OUTPUT}"
        )

    print(f"Saved: {SINGLE_LEVEL_OUTPUT}")


def download_pressure_levels(client: cdsapi.Client) -> None:
    """Download all selected ERA5 850 hPa data into one GRIB."""

    if file_is_valid(PRESSURE_LEVEL_OUTPUT):
        print(f"Skipping existing file: {PRESSURE_LEVEL_OUTPUT}")
        return

    request = {
        "product_type": ["reanalysis"],
        "variable": ERA5_PRESSURE_LEVEL_VARIABLES,
        "pressure_level": ["850"],
        "year": [YEAR],
        "month": MONTHS,
        "day": DAYS,
        "time": HOURS,
        "data_format": "grib",
        "download_format": "unarchived",
        "area": BELGIUM_AREA,
    }

    print()
    print("=" * 72)
    print("Downloading ERA5 850 hPa pressure-level data")
    print("=" * 72)
    print(f"Output     : {PRESSURE_LEVEL_OUTPUT}")
    print(f"Months    : {len(MONTHS)}")
    print(f"Days/month: {len(DAYS)}")
    print(f"Hours/day : {len(HOURS)}")
    print(f"Timestamps: {len(MONTHS) * len(DAYS) * len(HOURS)}")

    client.retrieve(
        "reanalysis-era5-pressure-levels",
        request,
        str(PRESSURE_LEVEL_OUTPUT),
    )

    if not file_is_valid(PRESSURE_LEVEL_OUTPUT):
        raise RuntimeError(
            f"ERA5 pressure-level download failed: "
            f"{PRESSURE_LEVEL_OUTPUT}"
        )

    print(f"Saved: {PRESSURE_LEVEL_OUTPUT}")


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    client = cdsapi.Client()

    download_single_levels(client)
    download_pressure_levels(client)

    print()
    print("=" * 72)
    print("ERA5 verification downloads complete")
    print("=" * 72)
    print(f"Single levels : {SINGLE_LEVEL_OUTPUT}")
    print(f"Pressure level: {PRESSURE_LEVEL_OUTPUT}")
    print("Expected matched timestamps per file: 384")


if __name__ == "__main__":
    main()