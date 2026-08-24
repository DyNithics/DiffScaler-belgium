from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from affine import Affine
from rasterio.warp import Resampling, reproject

from src_v2.common.io import save_pt_zst
from src_v2.common.plotting import plot_nan_mask, plot_raster_array
from src_v2.common.raster import load_grid


TARGET_ORDER = [
    "PMSL", "2mT", "dp2mT", "U10", "SNDPT", "V10", "Q850",
    "SST", "SSRadIn", "T850", "TP", "U850", "V850", "W850",
]

SINGLE_MAP = {
    "PMSL": "msl",
    "2mT": "t2m",
    "dp2mT": "d2m",
    "U10": "u10",
    "SNDPT": "sd",
    "V10": "v10",
    "SST": "sst",
}

PRESSURE_MAP = {
    "Q850": "q",
    "T850": "t",
    "U850": "u",
    "V850": "v",
    "W850": "w",
}


def get_highres_source(cfg: dict) -> str:
    """Return the selected high-resolution source."""
    source = str(cfg.get("highres", {}).get("source", "arome")).strip().lower()
    if source not in {"arome", "cerra"}:
        raise ValueError(
            f"Unsupported high-resolution source: {source!r}. "
            "Expected 'arome' or 'cerra'."
        )
    return source


def get_alignment_time_step_hours(cfg: dict) -> int:
    """Return the ERA5 sampling interval required by the selected source."""
    source = get_highres_source(cfg)
    if source == "cerra":
        step_hours = int(cfg.get("cerra", {}).get("temporal_resolution_hours", 3))
    else:
        step_hours = 1

    if step_hours <= 0:
        raise ValueError("Temporal resolution must be a positive number of hours.")
    return step_hours


def open_cfgrib(path: Path, **filter_by_keys) -> xr.Dataset:
    """Open a GRIB subset with cfgrib without creating an index file."""
    return xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={"filter_by_keys": filter_by_keys, "indexpath": ""},
    )


def era5_source_transform(ds: xr.Dataset) -> Affine:
    """Construct a north-up affine transform from ERA5 lon/lat centres."""
    lons = np.asarray(ds["longitude"].values, dtype=np.float64)
    lats = np.asarray(ds["latitude"].values, dtype=np.float64)

    if lons.ndim != 1 or lats.ndim != 1:
        raise ValueError("Expected one-dimensional ERA5 coordinates.")
    if len(lons) < 2 or len(lats) < 2:
        raise ValueError("ERA5 coordinates need at least two values.")

    dx = float(abs(lons[1] - lons[0]))
    dy = float(abs(lats[1] - lats[0]))
    west = float(np.nanmin(lons) - dx / 2.0)
    north = float(np.nanmax(lats) + dy / 2.0)
    return Affine(dx, 0.0, west, 0.0, -dy, north)


def ensure_north_to_south(arr: np.ndarray, ds: xr.Dataset) -> np.ndarray:
    """Ensure row zero corresponds to the northernmost latitude."""
    arr = np.asarray(arr)
    lats = np.asarray(ds["latitude"].values, dtype=np.float64)
    return np.flipud(arr) if lats[0] < lats[-1] else arr


def reproject_latlon_to_grid(
    arr: np.ndarray,
    ds: xr.Dataset,
    dst_transform: Affine,
    dst_crs: str,
    dst_shape: tuple[int, int],
    resampling: Resampling,
) -> np.ndarray:
    """Reproject one ERA5 lon/lat field to the configured low-res grid."""
    source = ensure_north_to_south(np.asarray(arr, dtype=np.float32), ds)
    out = np.full(dst_shape, np.nan, dtype=np.float32)

    reproject(
        source=source,
        destination=out,
        src_transform=era5_source_transform(ds),
        src_crs="EPSG:4326",
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return out


def accum_to_valid_time(ds_accum: xr.Dataset, var_name: str) -> dict[pd.Timestamp, np.ndarray]:
    """Flatten accumulated forecast dimensions into a valid-time lookup."""
    da = ds_accum[var_name]
    valid_time = np.asarray(ds_accum["valid_time"].values)
    flat_data = da.values.reshape(-1, da.shape[-2], da.shape[-1])
    flat_time = valid_time.reshape(-1)
    return {pd.Timestamp(timestamp): flat_data[i] for i, timestamp in enumerate(flat_time)}


def normalize_int_selection(value) -> list[int] | None:
    """Convert YAML scalar/list selections to integer lists."""
    if value is None or (isinstance(value, str) and value.lower() == "all"):
        return None
    if not isinstance(value, (list, tuple, set)):
        value = [value]
    return [int(item) for item in value]


def timestamp_matches_dates_config(timestamp: pd.Timestamp, dates_cfg: dict) -> bool:
    """Test whether a timestamp falls inside cfg['dates']."""
    timestamp = pd.Timestamp(timestamp)
    start_value = dates_cfg.get("start")
    end_value = dates_cfg.get("end")

    if start_value is not None and timestamp < pd.Timestamp(start_value):
        return False
    if end_value is not None and timestamp > pd.Timestamp(end_value):
        return False
    if start_value is not None or end_value is not None:
        return True

    years = normalize_int_selection(dates_cfg.get("year"))
    months = normalize_int_selection(dates_cfg.get("month"))
    days = normalize_int_selection(dates_cfg.get("day"))
    hours = normalize_int_selection(dates_cfg.get("hours", "all"))

    if years is not None and timestamp.year not in years:
        return False
    if months is not None and timestamp.month not in months:
        return False
    if days is not None and timestamp.day not in days:
        return False
    if hours is not None and timestamp.hour not in hours:
        return False
    return True


def select_time_indices(all_times: list[pd.Timestamp], cfg: dict) -> list[int]:
    """Select ERA5 timestamps matching dates and high-resolution cadence."""
    dates_cfg = cfg.get("dates", {})
    source = get_highres_source(cfg)
    step_hours = get_alignment_time_step_hours(cfg)

    selected_indices = []
    for index, timestamp in enumerate(all_times):
        timestamp = pd.Timestamp(timestamp)
        if not timestamp_matches_dates_config(timestamp, dates_cfg):
            continue
        if timestamp.minute != 0 or timestamp.second != 0:
            continue
        if timestamp.hour % step_hours != 0:
            continue
        selected_indices.append(index)

    if not selected_indices:
        first_available = all_times[0] if all_times else None
        last_available = all_times[-1] if all_times else None
        raise ValueError(
            "No ERA5 timestamps match the configured period and cadence.\n"
            f"Configured dates: {dates_cfg}\n"
            f"High-resolution source: {source.upper()}\n"
            f"Expected time step: {step_hours} hour(s)\n"
            f"First available: {first_available}\n"
            f"Last available: {last_available}"
        )

    selected_times = [pd.Timestamp(all_times[i]) for i in selected_indices]
    alignment_mode = "hourly" if step_hours == 1 else f"every {step_hours} hours"

    print(f"Selected high-resolution source: {source.upper()}")
    print(f"ERA5/high-resolution alignment mode: {alignment_mode}")
    print("\nERA5 date filtering")
    print("-------------------")
    print("High-resolution source:", source.upper())
    print("Expected time step     :", f"{step_hours} hour" + ("" if step_hours == 1 else "s"))
    print("Available timesteps    :", len(all_times))
    print("Selected timesteps     :", len(selected_indices))
    print("First selected time    :", selected_times[0])
    print("Last selected time     :", selected_times[-1])
    print("Selected hours         :", sorted({t.hour for t in selected_times}))
    return selected_indices


def fill_remaining_nans(
    arr2d: np.ndarray,
    source_arr: np.ndarray,
    source_ds: xr.Dataset,
    dst_transform: Affine,
    dst_crs: str,
    dst_shape: tuple[int, int],
) -> np.ndarray:
    """Fill bilinear reprojection gaps using nearest-neighbour reprojection."""
    if not np.isnan(arr2d).any():
        return arr2d
    nearest = reproject_latlon_to_grid(
        source_arr, source_ds, dst_transform, dst_crs, dst_shape, Resampling.nearest
    )
    return np.where(np.isnan(arr2d), nearest, arr2d)


def run_process_era5_lowres(cfg: dict) -> None:
    grid = load_grid(cfg)
    low = grid["lowres"]

    dst_height = int(low["height"])
    dst_width = int(low["width"])
    dst_shape = (dst_height, dst_width)
    dst_crs = str(low["crs"])
    dst_transform = Affine(*low["transform"])

    single_file = Path(cfg["paths"]["era5_single_levels_file"])
    pressure_file = Path(cfg["paths"]["era5_850hpa_file"])

    if not single_file.exists():
        raise FileNotFoundError(f"ERA5 single-level GRIB not found: {single_file}")
    if not pressure_file.exists():
        raise FileNotFoundError(f"ERA5 pressure-level GRIB not found: {pressure_file}")

    report_dir = Path(cfg["paths"]["reports"]) / "era5"
    report_dir.mkdir(parents=True, exist_ok=True)

    out_file = (
        Path(cfg["paths"]["processed"])
        / cfg["outputs"]["lowres_dir"]
        / cfg["outputs"]["era5_lowres_ptzst"]
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    ds_single = ds_pressure = ds_ssrd = ds_tp = None

    try:
        ds_single = open_cfgrib(single_file, typeOfLevel="surface")
        ds_pressure = xr.open_dataset(
            pressure_file,
            engine="cfgrib",
            backend_kwargs={"indexpath": ""},
        )
        ds_ssrd = open_cfgrib(single_file, shortName="ssrd")
        ds_tp = open_cfgrib(single_file, shortName="tp")

        ssrd_by_time = accum_to_valid_time(ds_ssrd, "ssrd")
        tp_by_time = accum_to_valid_time(ds_tp, "tp")

        all_times = [pd.Timestamp(value) for value in ds_single["time"].values]
        selected_indices = select_time_indices(all_times, cfg)

        samples = []
        nan_report = {}

        for output_index, source_index in enumerate(selected_indices):
            valid_time = all_times[source_index]
            print(
                f"[{output_index + 1}/{len(selected_indices)}] "
                f"Processing ERA5 {valid_time}"
            )

            item = {"ref_time": valid_time.to_pydatetime()}

            for target_name in TARGET_ORDER:
                source_arr = None
                source_ds = None

                if target_name in SINGLE_MAP:
                    source_name = SINGLE_MAP[target_name]
                    source_arr = ds_single[source_name].isel(time=source_index).values
                    source_ds = ds_single
                    arr2d = reproject_latlon_to_grid(
                        source_arr, source_ds, dst_transform, dst_crs,
                        dst_shape, Resampling.bilinear,
                    )

                elif target_name in PRESSURE_MAP:
                    source_name = PRESSURE_MAP[target_name]
                    source_arr = ds_pressure[source_name].isel(time=source_index).values
                    source_ds = ds_pressure
                    arr2d = reproject_latlon_to_grid(
                        source_arr, source_ds, dst_transform, dst_crs,
                        dst_shape, Resampling.bilinear,
                    )

                elif target_name == "SSRadIn":
                    source_arr = ssrd_by_time.get(valid_time)
                    source_ds = ds_ssrd
                    arr2d = (
                        np.zeros(dst_shape, dtype=np.float32)
                        if source_arr is None
                        else reproject_latlon_to_grid(
                            source_arr, source_ds, dst_transform, dst_crs,
                            dst_shape, Resampling.bilinear,
                        )
                    )

                elif target_name == "TP":
                    source_arr = tp_by_time.get(valid_time)
                    source_ds = ds_tp
                    arr2d = (
                        np.zeros(dst_shape, dtype=np.float32)
                        if source_arr is None
                        else reproject_latlon_to_grid(
                            source_arr, source_ds, dst_transform, dst_crs,
                            dst_shape, Resampling.bilinear,
                        )
                    )

                else:
                    raise KeyError(f"Unsupported target variable: {target_name}")

                n_nan_before_fill = int(np.isnan(arr2d).sum())
                nan_report[target_name] = nan_report.get(target_name, 0) + n_nan_before_fill

                if n_nan_before_fill > 0 and source_arr is not None and source_ds is not None:
                    arr2d = fill_remaining_nans(
                        arr2d, source_arr, source_ds, dst_transform,
                        dst_crs, dst_shape,
                    )

                n_nan_after_fill = int(np.isnan(arr2d).sum())
                if (
                    n_nan_after_fill > 0
                    and target_name != "SST"
                    and not cfg.get("allow_nan_after_reprojection", False)
                ):
                    plot_nan_mask(
                        arr2d,
                        report_dir / f"nanmask_{target_name}_{output_index:03d}.png",
                        title=f"ERA5 NaN mask {target_name} t={output_index}",
                    )
                    raise ValueError(
                        f"ERA5 {target_name} at selected timestep {output_index} "
                        f"({valid_time}) contains {n_nan_after_fill} NaNs after "
                        "reprojection and nearest-neighbour filling."
                    )

                if np.isnan(arr2d).any():
                    finite_values = arr2d[np.isfinite(arr2d)]
                    fill_value = 0.0 if finite_values.size == 0 else float(finite_values.mean())
                    arr2d = np.nan_to_num(arr2d, nan=fill_value)

                arr2d = arr2d.astype(np.float32, copy=False)
                item[target_name] = torch.tensor(arr2d, dtype=torch.float32)

                if output_index == 0:
                    plot_raster_array(
                        arr2d,
                        report_dir / f"{target_name}_t000.png",
                        title=f"ERA5 {target_name} {valid_time}",
                    )

            samples.append(item)

        if not samples:
            raise RuntimeError("No ERA5 samples were generated.")

        save_pt_zst(samples, out_file)

        source = get_highres_source(cfg)
        step_hours = get_alignment_time_step_hours(cfg)
        summary = {
            "output": str(out_file),
            "n_timesteps": len(samples),
            "configured_dates": cfg.get("dates", {}),
            "highres_source": source,
            "alignment_time_step_hours": step_hours,
            "target_order": TARGET_ORDER,
            "shape": [dst_height, dst_width],
            "crs": dst_crs,
            "resolution_m": low["resolution_m"],
            "nan_report_before_nearest_fill": nan_report,
            "first_ref_time": str(samples[0]["ref_time"]),
            "last_ref_time": str(samples[-1]["ref_time"]),
        }

        report_file = report_dir / "era5_processed_summary.json"
        with report_file.open("w") as f:
            json.dump(summary, f, indent=2)

        print("\nERA5 processing completed.")
        print("High-resolution source:", source.upper())
        print("Saved ERA5 lowres:", out_file)
        print("Saved report:", report_file)
        print("Timesteps:", len(samples))
        print("First timestamp:", samples[0]["ref_time"])
        print("Last timestamp :", samples[-1]["ref_time"])

    finally:
        for dataset in (ds_single, ds_pressure, ds_ssrd, ds_tp):
            if dataset is not None:
                dataset.close()