from __future__ import annotations

from pathlib import Path

import cdsapi
import pandas as pd


def build_cds_date_lists(dates_cfg: dict):
    """
    Build CDS year/month/day lists from either:

    dates:
      start: "2026-06-03 00:00:00"
      end:   "2026-06-04 00:00:00"

    or the older form:

    dates:
      year: ["2026"]
      month: ["06"]
      day: ["03"]
    """
    start_value = dates_cfg.get("start")
    end_value = dates_cfg.get("end")

    if start_value is not None or end_value is not None:
        if start_value is None or end_value is None:
            raise ValueError(
                "When using explicit dates, both dates.start and "
                "dates.end must be provided."
            )

        start = pd.Timestamp(start_value).normalize()
        end = pd.Timestamp(end_value).normalize()

        if end < start:
            raise ValueError(
                f"dates.end ({end}) is earlier than dates.start ({start})."
            )

        selected_days = pd.date_range(
            start=start,
            end=end,
            freq="D",
        )

        years = sorted(
            {
                timestamp.strftime("%Y")
                for timestamp in selected_days
            }
        )

        months = sorted(
            {
                timestamp.strftime("%m")
                for timestamp in selected_days
            }
        )

        days = sorted(
            {
                timestamp.strftime("%d")
                for timestamp in selected_days
            }
        )

        return years, months, days

    try:
        years = [
            str(value)
            for value in dates_cfg["year"]
        ]

        months = [
            f"{int(value):02d}"
            for value in dates_cfg["month"]
        ]

        days = [
            f"{int(value):02d}"
            for value in dates_cfg["day"]
        ]

    except KeyError as exc:
        raise KeyError(
            "dates must contain either start/end or year/month/day."
        ) from exc

    return years, months, days


def run_download_era5(cfg):
    bbox = cfg["era5"]["download_bbox_wgs84"]
    lon_min, lat_min, lon_max, lat_max = bbox

    # CDS API expects: North, West, South, East
    area = [
        lat_max,
        lon_min,
        lat_min,
        lon_max,
    ]

    single_file = Path(
        cfg["paths"]["era5_single_levels_file"]
    )

    pressure_file = Path(
        cfg["paths"]["era5_850hpa_file"]
    )

    single_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pressure_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    years, months, days = build_cds_date_lists(
        cfg["dates"]
    )

    hours = [
        f"{hour:02d}:00"
        for hour in range(24)
    ]

    print("ERA5 download selection:")
    print("Years :", years)
    print("Months:", months)
    print("Days  :", days)
    print("Hours :", hours[0], "to", hours[-1])
    print("Area  :", area)

    client = cdsapi.Client()

    print("\nDownloading ERA5 single levels to:")
    print(single_file)

    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "format": "grib",
            "variable": [
                "2m_temperature",
                "2m_dewpoint_temperature",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "mean_sea_level_pressure",
                "sea_surface_temperature",
                "snow_depth",
                "surface_solar_radiation_downwards",
                "total_precipitation",
            ],
            "year": years,
            "month": months,
            "day": days,
            "time": hours,
            "area": area,
        },
        str(single_file),
    )

    print("\nDownloading ERA5 850 hPa to:")
    print(pressure_file)

    client.retrieve(
        "reanalysis-era5-pressure-levels",
        {
            "product_type": "reanalysis",
            "format": "grib",
            "pressure_level": "850",
            "variable": [
                "temperature",
                "u_component_of_wind",
                "v_component_of_wind",
                "vertical_velocity",
                "specific_humidity",
            ],
            "year": years,
            "month": months,
            "day": days,
            "time": hours,
            "area": area,
        },
        str(pressure_file),
    )

    print("\nERA5 download complete.")
    print("Single-level file:", single_file)
    print("850 hPa file     :", pressure_file)