from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import torch
import xarray as xr
from scipy.spatial import cKDTree

from .io_utils import save_pt_zst
from .paths import PipelinePaths


def open_groups(path: Path, targets: list[str]):
    common = {"indexpath": ""}
    ds_2m = ds_10m = None

    if "2mT" in targets:
        ds_2m = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={
                **common,
                "filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 2},
            },
        )
        if "t2m" not in ds_2m:
            raise KeyError(f"CERRA 2m group lacks t2m; available: {list(ds_2m.data_vars)}")

    if "UV" in targets:
        ds_10m = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={
                **common,
                "filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 10},
            },
        )
        missing = {"si10", "wdir10"}.difference(ds_10m.data_vars)
        if missing:
            raise KeyError(f"CERRA 10m group is missing {sorted(missing)}")

    return ds_2m, ds_10m


def get_times(ds):
    values = ds.valid_time.values if "valid_time" in ds.coords else ds.time.values
    return pd.DatetimeIndex(pd.to_datetime(values))


def build_mapping(longitude, latitude, grid):
    longitude = ((np.asarray(longitude, dtype=float) + 180) % 360) - 180
    latitude = np.asarray(latitude, dtype=float)
    valid = np.isfinite(longitude) & np.isfinite(latitude)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", grid["crs"], always_xy=True)
    source_x, source_y = transformer.transform(longitude[valid], latitude[valid])
    tree = cKDTree(np.column_stack([source_x, source_y]))

    xmin, ymin, xmax, ymax = map(float, grid["bounds"])
    resolution = float(grid["resolution_m"])
    width, height = int(grid["width"]), int(grid["height"])

    x = xmin + resolution * (np.arange(width) + 0.5)
    y = ymax - resolution * (np.arange(height) + 0.5)
    xx, yy = np.meshgrid(x, y)

    distances, local = tree.query(np.column_stack([xx.ravel(), yy.ravel()]), k=1)
    indices = np.flatnonzero(valid)[local]
    return indices, distances, (height, width)


def remap(field, indices, shape):
    return np.asarray(field, dtype=np.float32).ravel()[indices].reshape(shape)


def wind_to_uv(speed, direction):
    radians = np.deg2rad(direction)
    return (
        np.asarray(-speed * np.sin(radians), dtype=np.float32),
        np.asarray(-speed * np.cos(radians), dtype=np.float32),
    )


def process_cerra(cfg: dict, paths: PipelinePaths):
    if not paths.grid_file.is_file():
        raise FileNotFoundError(f"Run grid first: {paths.grid_file}")

    grid = json.loads(paths.grid_file.read_text(encoding="utf-8"))["highres"]
    targets = list(cfg["highres"]["targets"])
    input_file = Path(cfg["raw_inputs"]["cerra"])
    max_distance_km = float(
        cfg.get("processing", {}).get("cerra_max_nearest_distance_km", 15.0)
    )

    ds_2m, ds_10m = open_groups(input_file, targets)

    try:
        time_by_target = {}
        if ds_2m is not None:
            time_by_target["2mT"] = get_times(ds_2m)
        if ds_10m is not None:
            time_by_target["UV"] = get_times(ds_10m)
        if len(time_by_target) == 2 and not time_by_target["2mT"].equals(time_by_target["UV"]):
            raise ValueError("CERRA 2mT and UV timestamps differ.")

        times = time_by_target[targets[0]]
        start = pd.Timestamp(cfg["dates"]["start"])
        end = pd.Timestamp(cfg["dates"]["end"])
        selected = np.flatnonzero((times >= start) & (times <= end))
        if not len(selected):
            raise ValueError("No CERRA timestamps fall in the configured date range.")

        coordinate_ds = ds_2m if ds_2m is not None else ds_10m
        indices, distances, shape = build_mapping(
            coordinate_ds.longitude.values,
            coordinate_ds.latitude.values,
            grid,
        )

        maximum_distance_km = float(distances.max() / 1000.0)
        if maximum_distance_km > max_distance_km:
            raise ValueError(
                f"CERRA does not safely cover the final high-resolution grid. "
                f"Maximum nearest-source distance is {maximum_distance_km:.2f} km, "
                f"above configured limit {max_distance_km:.2f} km. "
                "Use a CERRA file covering a larger area or choose another high-resolution source."
            )

        samples = {target: [] for target in targets}

        for count, index in enumerate(selected, 1):
            timestamp = pd.Timestamp(times[int(index)])
            print(f"[{count}/{len(selected)}] Processing CERRA {timestamp}")

            if "2mT" in targets:
                array = remap(ds_2m.t2m.isel(time=int(index)).values, indices, shape)
                samples["2mT"].append(
                    {
                        "ref_time": timestamp.to_pydatetime(),
                        "2mT": torch.from_numpy(array.astype(np.float32)),
                    }
                )

            if "UV" in targets:
                speed = ds_10m.si10.isel(time=int(index)).values
                direction = ds_10m.wdir10.isel(time=int(index)).values
                u10, v10 = wind_to_uv(speed, direction)
                samples["UV"].append(
                    {
                        "ref_time": timestamp.to_pydatetime(),
                        "U10": torch.from_numpy(remap(u10, indices, shape).astype(np.float32)),
                        "V10": torch.from_numpy(remap(v10, indices, shape).astype(np.float32)),
                    }
                )

        outputs = {}
        report_targets = {}
        for target, target_samples in samples.items():
            output = paths.cerra_processed(target)
            save_pt_zst(target_samples, output)
            outputs[target] = output
            report_targets[target] = {
                "output": str(output),
                "samples": len(target_samples),
                "first_time": str(target_samples[0]["ref_time"]),
                "last_time": str(target_samples[-1]["ref_time"]),
            }
            print(f"Saved CERRA {target}:", output)

        report = {
            "input": str(input_file),
            "targets": report_targets,
            "shape": list(shape),
            "nearest_source_distance_km": {
                "min": float(distances.min() / 1000),
                "mean": float(distances.mean() / 1000),
                "max": maximum_distance_km,
                "allowed_max": max_distance_km,
            },
        }
        (paths.reports_dir / "cerra_processed_summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return outputs
    finally:
        if ds_2m is not None:
            ds_2m.close()
        if ds_10m is not None:
            ds_10m.close()
