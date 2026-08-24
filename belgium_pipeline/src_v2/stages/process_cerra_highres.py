from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import torch
import xarray as xr
import zstandard as zstd
from scipy.spatial import cKDTree

from src_v2.common.config import metadata_path
from src_v2.common.highres_source import get_highres_source, get_processed_highres_file
from src_v2.common.highres_target import get_highres_targets

SCRIPT_VERSION = "2026-08-04-multitarget-v1"


def save_pt_zst(obj, output_file: Path) -> None:
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    output_file.write_bytes(zstd.ZstdCompressor(level=3).compress(buffer.getvalue()))


def normalize_longitude(longitude: np.ndarray) -> np.ndarray:
    longitude = np.asarray(longitude, dtype=np.float64)
    return ((longitude + 180.0) % 360.0) - 180.0


def open_cerra_groups(grib_file: Path, targets: list[str]):
    common = {"indexpath": ""}
    ds_2m = None
    ds_10m = None

    if "2mT" in targets:
        ds_2m = xr.open_dataset(
            grib_file,
            engine="cfgrib",
            backend_kwargs={
                **common,
                "filter_by_keys": {
                    "typeOfLevel": "heightAboveGround",
                    "level": 2,
                },
            },
        )
        if "t2m" not in ds_2m.data_vars:
            raise KeyError(
                "CERRA 2mT processing requires variable 't2m'. "
                f"Available variables: {list(ds_2m.data_vars)}"
            )

    if "UV" in targets:
        ds_10m = xr.open_dataset(
            grib_file,
            engine="cfgrib",
            backend_kwargs={
                **common,
                "filter_by_keys": {
                    "typeOfLevel": "heightAboveGround",
                    "level": 10,
                },
            },
        )
        missing = {"si10", "wdir10"}.difference(ds_10m.data_vars)
        if missing:
            raise KeyError(
                "CERRA UV processing requires 'si10' and 'wdir10'. "
                f"Missing: {sorted(missing)}. "
                f"Available variables: {list(ds_10m.data_vars)}"
            )

    return ds_2m, ds_10m


def get_target_grid(cfg: dict) -> dict:
    grid_file = metadata_path(cfg, "grid_definition.json")
    with grid_file.open("r", encoding="utf-8") as file_handle:
        grid = json.load(file_handle)

    highres = grid["highres"]
    width = int(highres["width"])
    height = int(highres["height"])
    resolution = float(highres["resolution_m"])
    xmin, ymin, xmax, ymax = map(float, highres["bounds"])

    x = xmin + resolution * (np.arange(width) + 0.5)
    y = ymax - resolution * (np.arange(height) + 0.5)
    xx, yy = np.meshgrid(x, y)

    return {
        "x": x,
        "y": y,
        "xx": xx,
        "yy": yy,
        "shape": (height, width),
        "bounds": [xmin, ymin, xmax, ymax],
        "crs": highres["crs"],
        "resolution_m": resolution,
    }


def build_native_to_target_mapping(longitude, latitude, target_grid):
    longitude = normalize_longitude(longitude)
    latitude = np.asarray(latitude, dtype=np.float64)
    valid = np.isfinite(longitude) & np.isfinite(latitude)

    if not valid.any():
        raise ValueError("CERRA coordinates contain no finite points.")

    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326", target_grid["crs"], always_xy=True
    )
    source_x, source_y = transformer.transform(longitude[valid], latitude[valid])
    source_points = np.column_stack([source_x, source_y])
    target_points = np.column_stack(
        [target_grid["xx"].ravel(), target_grid["yy"].ravel()]
    )

    tree = cKDTree(source_points)
    distances_m, local_indices = tree.query(target_points, k=1)
    native_flat_indices = np.flatnonzero(valid)[local_indices]
    return native_flat_indices, distances_m


def wind_speed_direction_to_uv(speed, direction_degrees):
    direction_radians = np.deg2rad(direction_degrees)
    u10 = -speed * np.sin(direction_radians)
    v10 = -speed * np.cos(direction_radians)
    return np.asarray(u10, dtype=np.float32), np.asarray(v10, dtype=np.float32)


def remap_field(field, mapping_indices, target_shape):
    remapped = np.asarray(field, dtype=np.float32).ravel()[mapping_indices]
    return remapped.reshape(target_shape).astype(np.float32, copy=False)


def get_time_coordinate(ds: xr.Dataset) -> pd.DatetimeIndex:
    if "valid_time" in ds.coords:
        values = ds["valid_time"].values
    elif "time" in ds.coords:
        values = ds["time"].values
    else:
        raise KeyError("CERRA dataset contains neither valid_time nor time.")
    return pd.DatetimeIndex(pd.to_datetime(values))


def validate_target_samples(target, samples, expected_shape):
    expected_vars = ["2mT"] if target == "2mT" else ["U10", "V10"]
    if not samples:
        raise ValueError(f"No CERRA samples were created for {target}.")

    previous = None
    for index, sample in enumerate(samples):
        if "ref_time" not in sample:
            raise KeyError(f"CERRA {target} sample {index} has no ref_time.")
        current = pd.Timestamp(sample["ref_time"])
        if previous is not None and current <= previous:
            raise ValueError(f"CERRA {target} timestamps are not increasing.")
        previous = current

        for variable in expected_vars:
            if variable not in sample:
                raise KeyError(f"CERRA {target} sample {index} lacks {variable}.")
            value = sample[variable]
            array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
            if array.shape != expected_shape:
                raise ValueError(
                    f"CERRA {target}/{variable} sample {index} has shape "
                    f"{array.shape}; expected {expected_shape}."
                )
            if not np.isfinite(array).all():
                raise ValueError(
                    f"CERRA {target}/{variable} sample {index} contains non-finite values."
                )


def run_process_cerra_highres(cfg: dict) -> None:
    if get_highres_source(cfg) != "cerra":
        print("Skipping CERRA processing because highres.source is not 'cerra'.")
        return

    targets = get_highres_targets(cfg)
    input_file = Path(cfg["paths"]["cerra_raw_file"]).expanduser().resolve()

    if not input_file.is_file():
        raise FileNotFoundError(f"CERRA input file does not exist: {input_file}")

    print(f"\n========== Process CERRA ({SCRIPT_VERSION}) ==========")
    print("Targets:", targets)
    print("Input  :", input_file)

    ds_2m, ds_10m = open_cerra_groups(input_file, targets)

    try:
        time_by_target = {}
        if ds_2m is not None:
            time_by_target["2mT"] = get_time_coordinate(ds_2m)
        if ds_10m is not None:
            time_by_target["UV"] = get_time_coordinate(ds_10m)

        if len(time_by_target) == 2 and not time_by_target["2mT"].equals(time_by_target["UV"]):
            raise ValueError("CERRA 2mT and UV timestamps are not identical.")

        source_times = time_by_target[targets[0]]
        configured_start = pd.Timestamp(cfg["dates"]["start"])
        configured_end = pd.Timestamp(cfg["dates"]["end"])
        selected_indices = np.flatnonzero(
            (source_times >= configured_start) & (source_times <= configured_end)
        )

        if selected_indices.size == 0:
            raise ValueError(
                "No CERRA timestamps fall inside the configured period "
                f"{configured_start} to {configured_end}."
            )

        coordinate_ds = ds_2m if ds_2m is not None else ds_10m
        assert coordinate_ds is not None
        longitude = coordinate_ds["longitude"].values
        latitude = coordinate_ds["latitude"].values
        target_grid = get_target_grid(cfg)
        mapping_indices, distances_m = build_native_to_target_mapping(
            longitude, latitude, target_grid
        )

        print("Native CERRA shape:", longitude.shape)
        print(
            "Nearest-source distance [km]: "
            f"min={distances_m.min()/1000:.4f}, "
            f"mean={distances_m.mean()/1000:.4f}, "
            f"max={distances_m.max()/1000:.4f}"
        )

        samples_by_target = {target: [] for target in targets}

        for count, source_index in enumerate(selected_indices, start=1):
            timestamp = source_times[int(source_index)]
            print(f"[{count}/{len(selected_indices)}] Processing CERRA {timestamp}")

            if "2mT" in targets:
                assert ds_2m is not None
                t2m = ds_2m["t2m"].isel(time=int(source_index)).values
                samples_by_target["2mT"].append(
                    {
                        "ref_time": timestamp.to_pydatetime(),
                        "2mT": torch.from_numpy(
                            remap_field(t2m, mapping_indices, target_grid["shape"])
                        ),
                    }
                )

            if "UV" in targets:
                assert ds_10m is not None
                speed = ds_10m["si10"].isel(time=int(source_index)).values
                direction = ds_10m["wdir10"].isel(time=int(source_index)).values
                u10, v10 = wind_speed_direction_to_uv(speed, direction)
                samples_by_target["UV"].append(
                    {
                        "ref_time": timestamp.to_pydatetime(),
                        "U10": torch.from_numpy(
                            remap_field(u10, mapping_indices, target_grid["shape"])
                        ),
                        "V10": torch.from_numpy(
                            remap_field(v10, mapping_indices, target_grid["shape"])
                        ),
                    }
                )

        report_targets = {}
        for target in targets:
            samples = samples_by_target[target]
            validate_target_samples(target, samples, target_grid["shape"])
            output_file = get_processed_highres_file(cfg, target)
            save_pt_zst(samples, output_file)
            report_targets[target] = {
                "variables": ["2mT"] if target == "2mT" else ["U10", "V10"],
                "output_file": str(output_file),
                "samples": len(samples),
                "first_time": str(samples[0]["ref_time"]),
                "last_time": str(samples[-1]["ref_time"]),
            }
            print(f"Saved CERRA {target}:", output_file)

        report = {
            "script_version": SCRIPT_VERSION,
            "source": "CERRA",
            "targets": report_targets,
            "input_file": str(input_file),
            "shape": list(target_grid["shape"]),
            "source_resolution_m": 5500.0,
            "target_resolution_m": target_grid["resolution_m"],
            "nearest_source_distance_km": {
                "min": float(distances_m.min() / 1000),
                "mean": float(distances_m.mean() / 1000),
                "max": float(distances_m.max() / 1000),
            },
        }

        report_file = metadata_path(cfg, "cerra_processed_summary.json")
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("\nCERRA processing completed.")
        print("Saved report:", report_file)

    finally:
        if ds_2m is not None:
            ds_2m.close()
        if ds_10m is not None:
            ds_10m.close()