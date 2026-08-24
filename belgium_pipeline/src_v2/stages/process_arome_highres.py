"""Process both requested AROME high-resolution targets on the Belgium 2 km grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from affine import Affine
from pyproj import Transformer
from scipy.spatial import cKDTree

from src_v2.common.highres_source import get_highres_source, get_processed_highres_file
from src_v2.common.highres_target import get_highres_targets
from src_v2.common.io import save_pt_zst
from src_v2.common.plotting import plot_nan_mask, plot_raster_array
from src_v2.common.raster import load_grid

SCRIPT_VERSION = "2026-08-04-multitarget-v1"
EARTH_RADIUS_KM = 6371.0


def open_arome(path: Path, level_type: str) -> xr.Dataset:
    return xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={
            "filter_by_keys": {"typeOfLevel": level_type},
            "indexpath": "",
        },
    )


def lonlat_to_unit_xyz(lon, lat):
    lon_rad = np.deg2rad(np.asarray(lon, dtype=np.float64))
    lat_rad = np.deg2rad(np.asarray(lat, dtype=np.float64))
    cos_lat = np.cos(lat_rad)
    return np.column_stack(
        (
            (cos_lat * np.cos(lon_rad)).ravel(),
            (cos_lat * np.sin(lon_rad)).ravel(),
            np.sin(lat_rad).ravel(),
        )
    )


def destination_pixel_centres(dst_transform: Affine, dst_shape):
    height, width = dst_shape
    rows, cols = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    x = (
        dst_transform.c
        + (cols + 0.5) * dst_transform.a
        + (rows + 0.5) * dst_transform.b
    )
    y = (
        dst_transform.f
        + (cols + 0.5) * dst_transform.d
        + (rows + 0.5) * dst_transform.e
    )
    return x, y


def build_arome_target_mapping(source_lon, source_lat, dst_transform, dst_crs, dst_shape):
    source_lon = np.asarray(source_lon, dtype=np.float64)
    source_lat = np.asarray(source_lat, dtype=np.float64)

    if source_lon.shape != source_lat.shape:
        raise ValueError(
            f"Longitude shape {source_lon.shape} does not match latitude shape {source_lat.shape}."
        )

    valid_source = np.isfinite(source_lon) & np.isfinite(source_lat)
    if not valid_source.any():
        raise ValueError("AROME coordinate arrays contain no finite points.")

    dst_x, dst_y = destination_pixel_centres(dst_transform, dst_shape)
    to_lonlat = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
    target_lon, target_lat = to_lonlat.transform(dst_x, dst_y)

    source_xyz = lonlat_to_unit_xyz(source_lon[valid_source], source_lat[valid_source])
    target_xyz = lonlat_to_unit_xyz(target_lon, target_lat)
    tree = cKDTree(source_xyz)
    chord_distance, local_index = tree.query(target_xyz, k=1)

    valid_flat_indices = np.flatnonzero(valid_source.ravel())
    source_flat_indices = valid_flat_indices[local_index].reshape(dst_shape)
    angular_distance = 2.0 * np.arcsin(np.clip(chord_distance / 2.0, 0.0, 1.0))
    distance_km = (EARTH_RADIUS_KM * angular_distance).reshape(dst_shape)

    print(
        "AROME nearest-source distance [km]:",
        f"min={float(np.nanmin(distance_km)):.4f}",
        f"mean={float(np.nanmean(distance_km)):.4f}",
        f"max={float(np.nanmax(distance_km)):.4f}",
    )

    if float(np.nanmax(distance_km)) > 10.0:
        raise ValueError(
            "Some target cells are more than 10 km from the nearest native AROME point."
        )

    return source_flat_indices, distance_km.astype(np.float32)


def remap_arome_field(source_field, source_index_map, source_shape, field_name):
    source_field = np.squeeze(np.asarray(source_field, dtype=np.float32))
    if source_field.ndim != 2:
        raise ValueError(f"{field_name} must be 2D after squeeze; got {source_field.shape}.")
    if source_field.shape != source_shape:
        raise ValueError(
            f"{field_name} shape {source_field.shape} does not match source shape {source_shape}."
        )
    return source_field.ravel()[source_index_map.ravel()].reshape(
        source_index_map.shape
    ).astype(np.float32, copy=False)


def find_height_index(levels, requested_height):
    levels = np.atleast_1d(np.asarray(levels, dtype=float))
    matches = np.where(np.isclose(levels, requested_height))[0]
    if matches.size == 0:
        raise ValueError(
            f"Height {requested_height:g} m not found. Available levels: {levels.tolist()}"
        )
    return int(matches[0])


def get_valid_time_string(ds: xr.Dataset) -> str:
    if "valid_time" not in ds:
        raise KeyError("AROME dataset has no valid_time.")
    return np.datetime_as_string(ds["valid_time"].values, unit="s")


def check_array(arr, name, timestep, report_dir, nan_report):
    n_nan = int(np.isnan(arr).sum())
    nan_report[name] = nan_report.get(name, 0) + n_nan
    if n_nan:
        plot_nan_mask(
            arr,
            report_dir / f"nanmask_{name}_{timestep:03d}.png",
            title=f"AROME NaN mask {name} t={timestep}",
        )
        raise ValueError(f"AROME {name} at timestep {timestep} contains {n_nan} NaNs.")


def validate_samples(target, samples, expected_shape):
    expected_vars = ["2mT"] if target == "2mT" else ["U10", "V10"]
    if not samples:
        raise ValueError(f"No AROME samples created for {target}.")

    previous = None
    for index, sample in enumerate(samples):
        if "ref_time" not in sample:
            raise KeyError(f"AROME {target} sample {index} has no ref_time.")
        current = str(sample["ref_time"])
        if previous is not None and current <= previous:
            raise ValueError(f"AROME {target} timestamps are not strictly increasing.")
        previous = current

        for variable in expected_vars:
            if variable not in sample:
                raise KeyError(f"AROME {target} sample {index} lacks {variable}.")
            array = sample[variable].detach().cpu().numpy()
            if array.shape != expected_shape:
                raise ValueError(
                    f"AROME {target}/{variable} shape {array.shape}; expected {expected_shape}."
                )
            if not np.isfinite(array).all():
                raise ValueError(f"AROME {target}/{variable} contains non-finite data.")


def run_process_arome_highres(cfg: dict) -> None:
    if get_highres_source(cfg) != "arome":
        print("Skipping AROME processing because highres.source is not 'arome'.")
        return

    targets = get_highres_targets(cfg)
    print(f"\n========== Process AROME ({SCRIPT_VERSION}) ==========")
    print("Targets:", targets)

    grid = load_grid(cfg)
    high = grid["highres"]
    height = int(high["height"])
    width = int(high["width"])
    dst_shape = (height, width)
    dst_crs = str(high.get("crs", cfg["target_crs"]))
    dst_transform = Affine(*high["transform"])

    arome_dir = Path(cfg["paths"]["arome_raw"])
    files = sorted(arome_dir.rglob("*.grib")) or sorted(arome_dir.rglob("*.grb"))
    if not files:
        raise FileNotFoundError(f"No AROME GRIB files found in {arome_dir}")

    use_fake_v10 = bool(cfg.get("arome", {}).get("use_fake_v10", True))
    fake_v10_scale = float(cfg.get("arome", {}).get("fake_v10_scale", 0.7))

    report_dir = Path(cfg["paths"]["reports"]) / "arome"
    report_dir.mkdir(parents=True, exist_ok=True)

    samples_by_target = {target: [] for target in targets}
    nan_report = {}
    source_index_map = None
    source_distance_km = None
    source_grid_shape = None
    source_lon_reference = None
    source_lat_reference = None

    for timestep, file_path in enumerate(files):
        print(f"[{timestep + 1}/{len(files)}] Processing {file_path.name}")
        ds_hag = open_arome(file_path, "heightAboveGround")
        ds_surface = None

        try:
            if "unknown" not in ds_hag.data_vars:
                raise KeyError(
                    "'unknown' was not found in the heightAboveGround dataset. "
                    f"Variables: {list(ds_hag.data_vars)}"
                )

            levels = np.asarray(ds_hag["heightAboveGround"].values, dtype=float)
            source_lon = np.asarray(ds_hag["longitude"].values, dtype=np.float64)
            source_lat = np.asarray(ds_hag["latitude"].values, dtype=np.float64)

            if source_index_map is None:
                source_grid_shape = source_lon.shape
                source_lon_reference = source_lon.copy()
                source_lat_reference = source_lat.copy()
                source_index_map, source_distance_km = build_arome_target_mapping(
                    source_lon, source_lat, dst_transform, dst_crs, dst_shape
                )
                plot_raster_array(
                    source_distance_km,
                    report_dir / "AROME_source_distance_km.png",
                    title="Distance from Belgium target cells to nearest native AROME point [km]",
                )
            else:
                if source_lon.shape != source_grid_shape:
                    raise ValueError("AROME source-grid shape changed between files.")
                if not np.allclose(source_lon, source_lon_reference, equal_nan=True):
                    raise ValueError(f"AROME longitude grid changed in {file_path}.")
                if not np.allclose(source_lat, source_lat_reference, equal_nan=True):
                    raise ValueError(f"AROME latitude grid changed in {file_path}.")

            assert source_index_map is not None
            assert source_grid_shape is not None
            valid_time = get_valid_time_string(ds_hag)

            if "2mT" in targets:
                idx_2m = find_height_index(levels, 2.0)
                t2m = remap_arome_field(
                    ds_hag["unknown"].isel(heightAboveGround=idx_2m).values,
                    source_index_map,
                    source_grid_shape,
                    "2mT",
                )
                check_array(t2m, "2mT", timestep, report_dir, nan_report)
                samples_by_target["2mT"].append(
                    {
                        "ref_time": valid_time,
                        "2mT": torch.tensor(t2m, dtype=torch.float32),
                    }
                )
                if timestep == 0:
                    plot_raster_array(
                        t2m, report_dir / "AROME_2mT_t000.png", title="AROME 2mT t=0"
                    )

            if "UV" in targets:
                idx_u = find_height_index(levels, 0.0)
                u10 = remap_arome_field(
                    ds_hag["unknown"].isel(heightAboveGround=idx_u).values,
                    source_index_map,
                    source_grid_shape,
                    "U10",
                )

                if use_fake_v10:
                    v10 = (fake_v10_scale * u10).astype(np.float32, copy=False)
                else:
                    ds_surface = open_arome(file_path, "surface")
                    if "v10n" not in ds_surface:
                        raise KeyError(
                            "v10n was not found in the AROME surface dataset. "
                            "Set arome.use_fake_v10: true or adapt the V10 extraction."
                        )
                    v10 = remap_arome_field(
                        ds_surface["v10n"].values,
                        source_index_map,
                        source_grid_shape,
                        "V10",
                    )

                check_array(u10, "U10", timestep, report_dir, nan_report)
                check_array(v10, "V10", timestep, report_dir, nan_report)
                samples_by_target["UV"].append(
                    {
                        "ref_time": valid_time,
                        "U10": torch.tensor(u10, dtype=torch.float32),
                        "V10": torch.tensor(v10, dtype=torch.float32),
                    }
                )
                if timestep == 0:
                    plot_raster_array(
                        u10, report_dir / "AROME_U10_t000.png", title="AROME U10 t=0"
                    )
                    plot_raster_array(
                        v10,
                        report_dir / "AROME_V10_t000.png",
                        title=f"AROME V10 t=0 fake={use_fake_v10}",
                    )

        finally:
            ds_hag.close()
            if ds_surface is not None:
                ds_surface.close()

    if source_distance_km is None:
        raise RuntimeError("AROME target mapping was never created.")

    target_report = {}
    for target in targets:
        samples = samples_by_target[target]
        validate_samples(target, samples, dst_shape)
        output_file = get_processed_highres_file(cfg, target)
        save_pt_zst(samples, output_file)
        target_report[target] = {
            "output_file": str(output_file),
            "variables": ["2mT"] if target == "2mT" else ["U10", "V10"],
            "samples": len(samples),
            "first_time": str(samples[0]["ref_time"]),
            "last_time": str(samples[-1]["ref_time"]),
        }
        print(f"Saved AROME {target}:", output_file)

    summary = {
        "script_version": SCRIPT_VERSION,
        "source": "AROME",
        "targets": target_report,
        "arome_dir": str(arome_dir),
        "n_files": len(files),
        "shape": [height, width],
        "crs": dst_crs,
        "transform": list(dst_transform),
        "bounds": high.get("bounds"),
        "resolution_m": high["resolution_m"],
        "use_fake_v10": use_fake_v10 if "UV" in targets else None,
        "fake_v10_scale": fake_v10_scale if "UV" in targets else None,
        "nan_report": nan_report,
        "source_grid_shape": list(source_grid_shape),
        "source_distance_km": {
            "min": float(np.nanmin(source_distance_km)),
            "mean": float(np.nanmean(source_distance_km)),
            "max": float(np.nanmax(source_distance_km)),
        },
    }

    report_file = report_dir / "arome_processed_summary.json"
    report_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nAROME processing completed.")
    print("Saved report:", report_file)