from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xarray as xr
from affine import Affine
from rasterio.warp import Resampling, reproject

from .io_utils import save_pt_zst
from .paths import PipelinePaths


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


def open_cfgrib(path: Path, **filters) -> xr.Dataset:
    kwargs: dict[str, Any] = {"indexpath": ""}
    if filters:
        kwargs["filter_by_keys"] = filters
    return xr.open_dataset(path, engine="cfgrib", backend_kwargs=kwargs)


def source_transform(ds: xr.Dataset) -> Affine:
    lon = np.asarray(ds.longitude.values, dtype=float)
    lat = np.asarray(ds.latitude.values, dtype=float)
    dx = abs(float(lon[1] - lon[0]))
    dy = abs(float(lat[1] - lat[0]))
    return Affine(dx, 0, float(lon.min() - dx / 2), 0, -dy, float(lat.max() + dy / 2))


def north_up(array: np.ndarray, ds: xr.Dataset) -> np.ndarray:
    lat = np.asarray(ds.latitude.values)
    return np.flipud(array) if lat[0] < lat[-1] else array


def reproject_field(array, ds, dst_transform, dst_crs, dst_shape, resampling):
    output = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=north_up(np.asarray(array, dtype=np.float32), ds),
        destination=output,
        src_transform=source_transform(ds),
        src_crs="EPSG:4326",
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return output


def accumulated_lookup(ds: xr.Dataset, name: str):
    data = ds[name]
    times = np.asarray(ds.valid_time.values).reshape(-1)
    values = data.values.reshape(-1, data.shape[-2], data.shape[-1])
    return {pd.Timestamp(time): values[index] for index, time in enumerate(times)}


def dataset_times(ds: xr.Dataset):
    values = ds.valid_time.values if "valid_time" in ds.coords else ds.time.values
    return pd.DatetimeIndex(pd.to_datetime(values))


def select_indices(times, cfg):
    start = pd.Timestamp(cfg["dates"]["start"])
    end = pd.Timestamp(cfg["dates"]["end"])
    step = int(cfg.get("temporal_resolution_hours", 3))
    selected = [
        index
        for index, value in enumerate(times)
        if start <= pd.Timestamp(value) <= end
        and pd.Timestamp(value).minute == 0
        and pd.Timestamp(value).second == 0
        and pd.Timestamp(value).hour % step == 0
    ]
    if not selected:
        raise ValueError("No ERA5 timestamps match the configured period/cadence.")
    chosen = [pd.Timestamp(times[index]) for index in selected]
    print("Available timesteps:", len(times))
    print("Selected timesteps :", len(selected))
    print("Selected hours     :", sorted({value.hour for value in chosen}))
    return selected


def process_era5(cfg: dict, paths: PipelinePaths) -> Path:
    if not paths.grid_file.is_file():
        raise FileNotFoundError(f"Run grid first: {paths.grid_file}")

    grid_document = json.loads(paths.grid_file.read_text(encoding="utf-8"))
    grid = grid_document["lowres"]
    dst_shape = (int(grid["height"]), int(grid["width"]))
    dst_crs = str(grid["crs"])
    dst_transform = Affine(*grid["transform"][:6])

    single_file = Path(cfg["raw_inputs"]["era5_single_levels"])
    pressure_file = Path(cfg["raw_inputs"]["era5_pressure_850"])
    allow_nans = bool(cfg.get("processing", {}).get("allow_nan_after_reprojection", False))
    allow_missing_acc = bool(
        cfg.get("processing", {}).get("allow_missing_accumulated_as_zero", False)
    )

    print("ERA5 target grid:", dst_shape, dst_crs)
    print("Recommended CDS area [N,W,S,E]:", grid_document["source_download_bbox_wgs84"]["cds_area_nwse"])

    ds_single = ds_pressure = ds_ssrd = ds_tp = None
    try:
        ds_single = open_cfgrib(single_file, typeOfLevel="surface")
        ds_pressure = open_cfgrib(pressure_file)
        ds_ssrd = open_cfgrib(single_file, shortName="ssrd")
        ds_tp = open_cfgrib(single_file, shortName="tp")

        times = dataset_times(ds_single)
        pressure_times = dataset_times(ds_pressure)
        pressure_map = {pd.Timestamp(value): index for index, value in enumerate(pressure_times)}
        selected = select_indices(times, cfg)
        ssrd_map = accumulated_lookup(ds_ssrd, "ssrd")
        tp_map = accumulated_lookup(ds_tp, "tp")

        samples = []
        nan_counts = {name: 0 for name in TARGET_ORDER}

        for output_index, source_index in enumerate(selected, 1):
            timestamp = pd.Timestamp(times[source_index])
            print(f"[{output_index}/{len(selected)}] Processing ERA5 {timestamp}")
            item = {"ref_time": timestamp.to_pydatetime()}

            for target in TARGET_ORDER:
                if target in SINGLE_MAP:
                    ds = ds_single
                    array = np.squeeze(ds_single[SINGLE_MAP[target]].isel(time=source_index).values)
                elif target in PRESSURE_MAP:
                    if timestamp not in pressure_map:
                        raise KeyError(f"Pressure-level timestamp missing: {timestamp}")
                    ds = ds_pressure
                    array = np.squeeze(
                        ds_pressure[PRESSURE_MAP[target]].isel(time=pressure_map[timestamp]).values
                    )
                elif target == "SSRadIn":
                    ds, array = ds_ssrd, ssrd_map.get(timestamp)
                elif target == "TP":
                    ds, array = ds_tp, tp_map.get(timestamp)
                else:
                    raise KeyError(target)

                if array is None:
                    if allow_missing_acc and target in {"SSRadIn", "TP"}:
                        result = np.zeros(dst_shape, dtype=np.float32)
                    else:
                        raise KeyError(f"ERA5 {target} is missing at {timestamp}")
                else:
                    # Match the original DiffScaler preprocessing choice used in the
                    # successful Italy replication: nearest-neighbour to the 16-km grid.
                    result = reproject_field(
                        array,
                        ds,
                        dst_transform,
                        dst_crs,
                        dst_shape,
                        Resampling.nearest,
                    )

                nan_count = int(np.isnan(result).sum())
                nan_counts[target] += nan_count

                # SST is undefined over land in ERA5 and may legitimately contain NaNs.
                if target != "SST" and nan_count and not allow_nans:
                    raise ValueError(
                        f"ERA5 {target} at {timestamp} contains {nan_count} NaNs. "
                        "The ERA5 source GRIB probably does not fully cover the FINAL model grid. "
                        f"Redownload using area={grid_document['source_download_bbox_wgs84']['cds_area_nwse']}."
                    )

                item[target] = torch.from_numpy(np.asarray(result, dtype=np.float32))

            samples.append(item)

        save_pt_zst(samples, paths.era5_processed)

        report = {
            "output": str(paths.era5_processed),
            "n_timesteps": len(samples),
            "first_ref_time": str(samples[0]["ref_time"]),
            "last_ref_time": str(samples[-1]["ref_time"]),
            "selected_hours": sorted({pd.Timestamp(x["ref_time"]).hour for x in samples}),
            "shape": list(dst_shape),
            "resampling": "nearest",
            "nan_counts": nan_counts,
            "recommended_cds_area_nwse": grid_document["source_download_bbox_wgs84"]["cds_area_nwse"],
        }
        (paths.reports_dir / "era5_processed_summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print("Saved ERA5:", paths.era5_processed)
        return paths.era5_processed
    finally:
        for ds in (ds_single, ds_pressure, ds_ssrd, ds_tp):
            if ds is not None:
                ds.close()
