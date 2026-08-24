from __future__ import annotations

import shutil
from pathlib import Path

import cdsapi
import pandas as pd


DEFAULT_CERRA_VARIABLES = [
    "2m_temperature",
    "10m_wind_speed",
    "10m_wind_direction",
]


def get_highres_source(cfg: dict) -> str:
    """
    Return the selected high-resolution source.

    AROME remains the default so older configurations continue to work.
    """
    source = str(
        cfg.get("highres", {}).get("source", "arome")
    ).strip().lower()

    if source not in {"arome", "cerra"}:
        raise ValueError(
            f"Unsupported high-resolution source: {source!r}. "
            "Allowed values are 'arome' and 'cerra'."
        )

    return source


def get_configured_period(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Read and validate the configured inclusive start/end period."""
    dates_cfg = cfg.get("dates", {})

    if "start" not in dates_cfg or "end" not in dates_cfg:
        raise KeyError(
            "CERRA download requires cfg['dates']['start'] and "
            "cfg['dates']['end']."
        )

    start = pd.Timestamp(dates_cfg["start"])
    end = pd.Timestamp(dates_cfg["end"])

    if pd.isna(start) or pd.isna(end):
        raise ValueError(
            "Could not parse cfg['dates']['start'] or cfg['dates']['end']."
        )

    if end < start:
        raise ValueError(
            f"CERRA end time {end} is earlier than start time {start}."
        )

    return start, end


def get_cerra_timestamps(
    start: pd.Timestamp,
    end: pd.Timestamp,
    time_step_hours: int,
) -> pd.DatetimeIndex:
    """
    Build the CERRA timestamps requested from CDS.

    CERRA analysis data are normally available every three hours:
    00, 03, 06, 09, 12, 15, 18 and 21 UTC.
    """
    if time_step_hours <= 0:
        raise ValueError(
            "cerra.temporal_resolution_hours must be a positive integer."
        )

    # Generate the standard UTC analysis cycle first, then retain only
    # timestamps inside the configured inclusive interval.
    first_day = start.normalize()
    last_day = end.normalize() + pd.Timedelta(days=1)

    timestamps = pd.date_range(
        start=first_day,
        end=last_day,
        freq=f"{time_step_hours}h",
        inclusive="left",
    )

    selected = timestamps[
        (timestamps >= start)
        & (timestamps <= end)
    ]

    if len(selected) == 0:
        raise ValueError(
            "No CERRA analysis timestamps fall inside the configured period.\n"
            f"Configured start: {start}\n"
            f"Configured end  : {end}\n"
            f"Time step [h]  : {time_step_hours}"
        )

    return selected


def build_daily_request(
    cfg: dict,
    day_timestamps: pd.DatetimeIndex,
) -> dict:
    """Build one CDS request for one calendar day."""
    if len(day_timestamps) == 0:
        raise ValueError(
            "Cannot build a CERRA request for an empty timestamp selection."
        )

    cerra_cfg = cfg.get("cerra", {})
    day = pd.Timestamp(day_timestamps[0])

    return {
        "variable": cerra_cfg.get(
            "variables",
            DEFAULT_CERRA_VARIABLES,
        ),
        "level_type": cerra_cfg.get(
            "level_type",
            "surface_or_atmosphere",
        ),
        "data_type": [
            cerra_cfg.get(
                "data_type",
                "reanalysis",
            )
        ],
        "product_type": cerra_cfg.get(
            "product_type",
            "analysis",
        ),
        "year": [f"{day.year:04d}"],
        "month": [f"{day.month:02d}"],
        "day": [f"{day.day:02d}"],
        "time": [
            timestamp.strftime("%H:%M")
            for timestamp in day_timestamps
        ],
        "data_format": cerra_cfg.get(
            "data_format",
            "grib",
        ),
    }


def concatenate_grib_files(
    input_files: list[Path],
    output_file: Path,
) -> None:
    """
    Concatenate daily GRIB files into one GRIB file.

    GRIB messages can be concatenated byte-for-byte.
    """
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_file.open("wb") as destination:
        for input_file in input_files:
            if not input_file.exists():
                raise FileNotFoundError(
                    f"Temporary CERRA file is missing: {input_file}"
                )

            with input_file.open("rb") as source:
                shutil.copyfileobj(
                    source,
                    destination,
                    length=1024 * 1024,
                )


def run_download_cerra(cfg: dict) -> None:
    """
    Download the selected CERRA period from the CDS.

    The stage is skipped unless:

        highres:
          source: cerra

    Downloads are made one day at a time. This avoids the CDS
    year/month/day Cartesian-product problem for date ranges that cross
    month or year boundaries.
    """
    source = get_highres_source(cfg)

    if source != "cerra":
        print(
            "Skipping CERRA download because "
            f"highres.source={source!r}."
        )
        return

    cerra_cfg = cfg.get("cerra", {})

    dataset = cerra_cfg.get(
        "dataset",
        "reanalysis-cerra-single-levels",
    )

    time_step_hours = int(
        cerra_cfg.get(
            "temporal_resolution_hours",
            3,
        )
    )

    output_file = Path(
        cfg["paths"]["cerra_raw_file"]
    ).expanduser().resolve()

    overwrite = bool(
        cerra_cfg.get(
            "overwrite_download",
            True,
        )
    )

    if output_file.exists() and not overwrite:
        print("\nCERRA file already exists.")
        print("Skipping download:", output_file)
        return

    start, end = get_configured_period(cfg)

    timestamps = get_cerra_timestamps(
        start=start,
        end=end,
        time_step_hours=time_step_hours,
    )

    grouped_by_day = [
        pd.DatetimeIndex(group["timestamp"])
        for _, group in (
            pd.DataFrame({"timestamp": timestamps})
            .groupby(
                pd.DataFrame(
                    {"timestamp": timestamps}
                )["timestamp"].dt.date,
                sort=True,
            )
        )
    ]

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_dir = (
        output_file.parent
        / f".{output_file.stem}_daily_parts"
    )

    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)

    temporary_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========== Download CERRA ==========")
    print("Dataset              :", dataset)
    print("Configured start     :", start)
    print("Configured end       :", end)
    print("Temporal resolution  :", f"{time_step_hours} hours")
    print("Requested timestamps :", len(timestamps))
    print("First timestamp      :", timestamps[0])
    print("Last timestamp       :", timestamps[-1])
    print("Output file          :", output_file)
    print("Variables:")

    for variable in cerra_cfg.get(
        "variables",
        DEFAULT_CERRA_VARIABLES,
    ):
        print("  -", variable)

    client = cdsapi.Client()
    temporary_files: list[Path] = []

    try:
        for index, day_timestamps in enumerate(
            grouped_by_day,
            start=1,
        ):
            day = pd.Timestamp(
                day_timestamps[0]
            )

            request = build_daily_request(
                cfg,
                day_timestamps,
            )

            temporary_file = (
                temporary_dir
                / f"cerra_{day:%Y%m%d}.grib"
            )

            print(
                f"\n[{index}/{len(grouped_by_day)}] "
                f"Downloading {day:%Y-%m-%d}"
            )
            print(
                "Times:",
                ", ".join(request["time"]),
            )

            client.retrieve(
                dataset,
                request,
                str(temporary_file),
            )

            if not temporary_file.exists():
                raise FileNotFoundError(
                    "The CDS request completed but the expected "
                    f"file was not created: {temporary_file}"
                )

            if temporary_file.stat().st_size == 0:
                raise ValueError(
                    f"The downloaded CERRA file is empty: {temporary_file}"
                )

            temporary_files.append(
                temporary_file
            )

        concatenate_grib_files(
            input_files=temporary_files,
            output_file=output_file,
        )

        if not output_file.exists():
            raise FileNotFoundError(
                "CERRA download finished but the combined output file "
                f"was not created: {output_file}"
            )

        if output_file.stat().st_size == 0:
            raise ValueError(
                f"The combined CERRA file is empty: {output_file}"
            )

        print("\nCERRA download completed.")
        print("Saved:", output_file)
        print(
            "Size :",
            f"{output_file.stat().st_size / 1024**3:.3f} GB",
        )
        print(
            "Downloaded timestamps:",
            len(timestamps),
        )

    finally:
        if temporary_dir.exists():
            shutil.rmtree(
                temporary_dir,
                ignore_errors=True,
            )