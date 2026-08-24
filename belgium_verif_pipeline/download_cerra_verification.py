#!/usr/bin/env python3
"""
Download all selected 2025 CERRA verification timestamps into one GRIB.

Selection:
    Months: January through December
    Days:   07, 14, 21, 28
    Hours:  00, 03, 06, 09, 12, 15, 18, 21 UTC

Total:
    384 timestamps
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

OUTPUT_DIRECTORY = Path(
    "verification_data_2014"
)

OUTPUT_FILE = OUTPUT_DIRECTORY / (
    "CERRA_28122014.grib"
)


def file_is_valid(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if file_is_valid(OUTPUT_FILE):
        print(f"Skipping existing file: {OUTPUT_FILE}")
        return

    client = cdsapi.Client()

    request = {
        # Use the exact variable names from your working CERRA script.
        "variable": [
            "2m_temperature",
            "10m_wind_speed",
            "10m_wind_direction",
        ],

        # Keep these fields exactly as they appear in your working
        # CERRA CDS request.
        "level_type": "surface_or_atmosphere",
        "data_type": "reanalysis",
        "product_type": "analysis",

        "year": YEAR,
        "month": MONTHS,
        "day": DAYS,
        "time": HOURS,
        "data_format": "grib",
    }

    print("=" * 72)
    print("Downloading CERRA verification data")
    print("=" * 72)
    print(f"Output     : {OUTPUT_FILE}")
    print(f"Months    : {len(MONTHS)}")
    print(f"Days/month: {len(DAYS)}")
    print(f"Hours/day : {len(HOURS)}")
    print(f"Timestamps: {len(MONTHS) * len(DAYS) * len(HOURS)}")

    client.retrieve(
        "reanalysis-cerra-single-levels",
        request,
        str(OUTPUT_FILE),
    )

    if not file_is_valid(OUTPUT_FILE):
        raise RuntimeError(
            f"CERRA download failed: {OUTPUT_FILE}"
        )

    print()
    print(f"Saved: {OUTPUT_FILE}")
    print("Expected timestamps: 384")


if __name__ == "__main__":
    main()