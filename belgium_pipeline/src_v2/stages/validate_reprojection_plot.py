"""
Validate ERA5–AROME reprojection and test a corrected AROME remapping in memory.

This stage does NOT overwrite processed files.

It compares:
1. Processed ERA5 2mT on the saved 16 km EPSG:3035 grid.
2. ERA5 nearest-neighbour upscaled to the 2 km grid.
3. Current processed AROME 2mT.
4. Raw AROME 2mT remapped in memory using the cfgrib latitude/longitude arrays.

Place this file at:
    src_v2/stages/validate_reprojection_plot.py

Run:
    python -m src_v2.stages.validate_reprojection_plot \
        --config config_belgium.yaml \
        --time-index 0
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
import yaml
import zstandard as zstd
from affine import Affine
from pyproj import Transformer
from scipy.spatial import cKDTree

try:
    import geopandas as gpd
except ImportError:
    gpd = None

from src_v2.common.raster import load_grid


def load_pt_zst(path: Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("rb") as f:
        compressed = f.read()
    raw = zstd.ZstdDecompressor().decompress(compressed)
    try:
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(io.BytesIO(raw), map_location="cpu")


def as_numpy_2d(value: Any, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D after squeeze; got shape {arr.shape}")
    return arr.astype(np.float32, copy=False)


def normalize_time_string(value: Any) -> str:
    return str(value).replace("T", " ").split(".")[0]


def find_common_sample(era5_samples: list[dict], arome_samples: list[dict], time_index: int):
    if not era5_samples:
        raise ValueError("ERA5 file contains no samples.")
    if not arome_samples:
        raise ValueError("AROME file contains no samples.")
    if not 0 <= time_index < len(arome_samples):
        raise IndexError(f"time_index={time_index} outside AROME range 0..{len(arome_samples)-1}")

    arome_sample = arome_samples[time_index]
    arome_time = normalize_time_string(arome_sample.get("ref_time"))
    era5_index_by_time = {
        normalize_time_string(sample.get("ref_time")): i
        for i, sample in enumerate(era5_samples)
    }
    if arome_time in era5_index_by_time:
        era5_index = era5_index_by_time[arome_time]
    else:
        if time_index >= len(era5_samples):
            raise IndexError(f"No ERA5 timestamp match for {arome_time}")
        print("WARNING: no exact ERA5 timestamp match; using same list index.")
        era5_index = time_index

    return era5_index, time_index, era5_samples[era5_index], arome_sample


def get_outer_bounds(grid_entry: dict):
    if "bounds" in grid_entry:
        return tuple(map(float, grid_entry["bounds"]))
    transform_values = grid_entry.get("transform")
    if transform_values is None:
        raise KeyError("Grid has neither bounds nor transform.")
    transform = Affine(*transform_values)
    width = int(grid_entry["width"])
    height = int(grid_entry["height"])
    x0, y0 = transform * (0, 0)
    x1, y1 = transform * (width, height)
    xmin, xmax = sorted((float(x0), float(x1)))
    ymin, ymax = sorted((float(y0), float(y1)))
    return xmin, ymin, xmax, ymax


def open_arome_height_above_ground(path: Path) -> xr.Dataset:
    return xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={
            "filter_by_keys": {"typeOfLevel": "heightAboveGround"},
            "indexpath": "",
        },
    )


def extract_arome_2mt(ds: xr.Dataset) -> np.ndarray:
    if "heightAboveGround" not in ds.coords:
        raise KeyError("AROME dataset has no heightAboveGround coordinate.")
    levels = np.atleast_1d(np.asarray(ds["heightAboveGround"].values, dtype=float))
    print("AROME heightAboveGround levels:", levels)
    matching = np.where(np.isclose(levels, 2.0))[0]
    if matching.size == 0:
        raise ValueError(f"No 2 m level found. Available levels: {levels}")
    if "unknown" not in ds.data_vars:
        raise KeyError(f"'unknown' missing. Variables: {list(ds.data_vars)}")
    field = ds["unknown"]
    if "heightAboveGround" in field.dims:
        field = field.isel(heightAboveGround=int(matching[0]))
    result = np.squeeze(np.asarray(field.values, dtype=np.float32))
    if result.ndim != 2:
        raise ValueError(f"Raw AROME 2mT should be 2D; got {result.shape}")
    return result


def lonlat_to_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon_radians = np.deg2rad(np.asarray(lon, dtype=float))
    lat_radians = np.deg2rad(np.asarray(lat, dtype=float))
    cos_lat = np.cos(lat_radians)
    x = cos_lat * np.cos(lon_radians)
    y = cos_lat * np.sin(lon_radians)
    z = np.sin(lat_radians)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


def destination_centres(dst_transform: Affine, dst_shape: tuple[int, int]):
    height, width = dst_shape
    rows, cols = np.meshgrid(
        np.arange(height, dtype=float),
        np.arange(width, dtype=float),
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


def remap_arome_using_lonlat(
    source_field: np.ndarray,
    source_lon: np.ndarray,
    source_lat: np.ndarray,
    dst_transform: Affine,
    dst_crs: str,
    dst_shape: tuple[int, int],
):
    source_field = np.asarray(source_field, dtype=np.float32)
    source_lon = np.asarray(source_lon, dtype=float)
    source_lat = np.asarray(source_lat, dtype=float)

    if source_field.shape != source_lon.shape:
        raise ValueError(f"Field shape {source_field.shape} != longitude shape {source_lon.shape}")
    if source_field.shape != source_lat.shape:
        raise ValueError(f"Field shape {source_field.shape} != latitude shape {source_lat.shape}")

    dst_x, dst_y = destination_centres(dst_transform, dst_shape)
    transformer = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
    dst_lon, dst_lat = transformer.transform(dst_x, dst_y)

    valid_source = (
        np.isfinite(source_field)
        & np.isfinite(source_lon)
        & np.isfinite(source_lat)
    )
    if not np.any(valid_source):
        raise ValueError("Raw AROME field contains no finite geolocated points.")

    source_xyz = lonlat_to_xyz(source_lon[valid_source], source_lat[valid_source])
    target_xyz = lonlat_to_xyz(dst_lon, dst_lat)

    tree = cKDTree(source_xyz)
    chord_distance, nearest_index = tree.query(target_xyz, k=1)
    source_values = source_field[valid_source]
    remapped = source_values[nearest_index].reshape(dst_shape)

    angular_distance = 2.0 * np.arcsin(np.clip(chord_distance / 2.0, 0.0, 1.0))
    distance_km = (6371.0 * angular_distance).reshape(dst_shape)

    return remapped.astype(np.float32), distance_km.astype(np.float32)


def load_borders(border_file: Path, target_crs: str):
    if gpd is None:
        print("WARNING: geopandas unavailable; plotting without borders.")
        return None
    if not border_file.exists():
        print("WARNING: border file not found:", border_file)
        return None
    try:
        try:
            borders = gpd.read_file(border_file, engine="pyogrio")
        except Exception:
            borders = gpd.read_file(border_file)
        if borders.crs is None:
            raise ValueError(f"Border file has no CRS: {border_file}")
        return borders.to_crs(target_crs)
    except Exception as exc:
        print("WARNING: could not read borders; continuing without them.")
        print("Reason:", repr(exc))
        return None


def plot_field(ax, arr, extent, title, vmin, vmax, borders, cmap="coolwarm"):
    image = ax.imshow(
        arr,
        extent=extent,
        origin="upper",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    if borders is not None:
        borders.boundary.plot(ax=ax, linewidth=0.8, color="black", zorder=10)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("EPSG:3035 x [m]")
    ax.set_ylabel("EPSG:3035 y [m]")
    return image


def resolve_raw_arome_file(cfg: dict, time_index: int, processed_ref_time: Any) -> Path:
    raw_dir = Path(cfg["paths"]["arome_raw"])
    files = sorted(raw_dir.rglob("*.grib"))
    if not files:
        files = sorted(raw_dir.rglob("*.grb"))
    if not files:
        raise FileNotFoundError(f"No raw AROME GRIB files in {raw_dir}")
    if not 0 <= time_index < len(files):
        raise IndexError(f"time_index={time_index}, but only {len(files)} raw AROME files exist")
    selected = files[time_index]
    print("Raw AROME selection:")
    print("  file count:", len(files))
    print("  index     :", time_index)
    print("  file      :", selected)
    print("  processed ref_time:", processed_ref_time)
    return selected


def run_validate_reprojection_plot(cfg: dict, time_index: int = 0) -> None:
    grid = load_grid(cfg)
    low_grid = grid["lowres"]
    high_grid = grid["highres"]

    low_bounds = get_outer_bounds(low_grid)
    high_bounds = get_outer_bounds(high_grid)
    if not np.allclose(low_bounds, high_bounds):
        raise ValueError(f"Bounds differ. ERA5={low_bounds}, AROME={high_bounds}")

    xmin, ymin, xmax, ymax = high_bounds
    extent = [xmin, xmax, ymin, ymax]

    processed_dir = Path(cfg["paths"]["processed"])
    era5_file = processed_dir / cfg["outputs"]["lowres_dir"] / cfg["outputs"]["era5_lowres_ptzst"]
    arome_file = processed_dir / cfg["outputs"]["highres_dir"] / cfg["outputs"]["arome_2mt_ptzst"]
    border_file = processed_dir / cfg["outputs"]["static_dir"] / cfg["outputs"]["geojson"]
    report_dir = Path(cfg["paths"]["reports"]) / "reprojection_check"
    report_dir.mkdir(parents=True, exist_ok=True)

    print("Loading processed ERA5 :", era5_file)
    print("Loading processed AROME:", arome_file)
    era5_samples = load_pt_zst(era5_file)
    arome_samples = load_pt_zst(arome_file)

    era5_index, arome_index, era5_sample, arome_sample = find_common_sample(
        era5_samples, arome_samples, time_index
    )

    era5 = as_numpy_2d(era5_sample["2mT"], "ERA5 2mT")
    current_arome = as_numpy_2d(arome_sample["2mT"], "Current processed AROME 2mT")

    expected_low_shape = (int(low_grid["height"]), int(low_grid["width"]))
    expected_high_shape = (int(high_grid["height"]), int(high_grid["width"]))

    if era5.shape != expected_low_shape:
        raise ValueError(f"ERA5 shape {era5.shape} != {expected_low_shape}")
    if current_arome.shape != expected_high_shape:
        raise ValueError(f"AROME shape {current_arome.shape} != {expected_high_shape}")

    scale_y = expected_high_shape[0] // expected_low_shape[0]
    scale_x = expected_high_shape[1] // expected_low_shape[1]
    era5_nn = np.repeat(np.repeat(era5, scale_y, axis=0), scale_x, axis=1)

    raw_arome_file = resolve_raw_arome_file(cfg, arome_index, arome_sample.get("ref_time"))
    dst_transform = Affine(*high_grid["transform"])
    dst_crs = str(high_grid.get("crs", cfg["target_crs"]))

    raw_ds = open_arome_height_above_ground(raw_arome_file)
    try:
        raw_arome_2mt = extract_arome_2mt(raw_ds)
        raw_lon = np.asarray(raw_ds["longitude"].values, dtype=float)
        raw_lat = np.asarray(raw_ds["latitude"].values, dtype=float)
        raw_valid_time = raw_ds["valid_time"].values if "valid_time" in raw_ds else None

        print("\nRaw AROME diagnostics")
        print("  field shape     :", raw_arome_2mt.shape)
        print("  coordinate shape:", raw_lon.shape)
        print("  longitude range :", float(np.nanmin(raw_lon)), "to", float(np.nanmax(raw_lon)))
        print("  latitude range  :", float(np.nanmin(raw_lat)), "to", float(np.nanmax(raw_lat)))
        print("  raw valid_time  :", raw_valid_time)

        corrected_arome, source_distance_km = remap_arome_using_lonlat(
            raw_arome_2mt,
            raw_lon,
            raw_lat,
            dst_transform,
            dst_crs,
            expected_high_shape,
        )
    finally:
        raw_ds.close()

    print("\nCorrected in-memory AROME diagnostics")
    print("  shape:", corrected_arome.shape)
    print(
        "  nearest-source distance [km]:",
        f"min={np.nanmin(source_distance_km):.4f}",
        f"mean={np.nanmean(source_distance_km):.4f}",
        f"max={np.nanmax(source_distance_km):.4f}",
    )

    common_values = np.concatenate([
        era5[np.isfinite(era5)],
        current_arome[np.isfinite(current_arome)],
        corrected_arome[np.isfinite(corrected_arome)],
    ])
    vmin, vmax = np.nanpercentile(common_values, [1.0, 99.0])
    borders = load_borders(border_file, cfg["target_crs"])
    ref_time = str(arome_sample.get("ref_time"))

    # Plot 1: four-way comparison
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), constrained_layout=True)
    temp_image = plot_field(
        axes[0], era5, extent,
        f"ERA5 2mT\n{era5.shape[0]}×{era5.shape[1]} @ {float(low_grid['resolution_m'])/1000:g} km",
        vmin, vmax, borders,
    )
    plot_field(axes[1], era5_nn, extent, f"ERA5 nearest-neighbour upscale\n{era5_nn.shape[0]}×{era5_nn.shape[1]}", vmin, vmax, borders)
    plot_field(axes[2], current_arome, extent, "Current processed AROME 2mT", vmin, vmax, borders)
    plot_field(axes[3], corrected_arome, extent, "AROME corrected in memory\nusing cfgrib latitude/longitude", vmin, vmax, borders)
    fig.suptitle(
        f"ERA5–AROME reprojection test | {ref_time}\n"
        f"Common EPSG:3035 outer bounds: [{xmin:.0f}, {ymin:.0f}, {xmax:.0f}, {ymax:.0f}]"
    )
    cbar = fig.colorbar(temp_image, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08)
    cbar.set_label("2 m temperature [same units as processed files]")
    comparison_file = report_dir / f"era5_arome_corrected_comparison_t{arome_index:03d}.png"
    fig.savefig(comparison_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: current vs corrected
    correction_difference = corrected_arome - current_arome
    difference_limit = float(np.nanpercentile(np.abs(correction_difference), 99.0))
    if not np.isfinite(difference_limit) or np.isclose(difference_limit, 0.0):
        difference_limit = 1.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    temp_image = plot_field(axes[0], current_arome, extent, "Current processed AROME", vmin, vmax, borders)
    plot_field(axes[1], corrected_arome, extent, "Corrected AROME in memory", vmin, vmax, borders)
    diff_image = plot_field(
        axes[2], correction_difference, extent, "Corrected − current AROME",
        -difference_limit, difference_limit, borders, cmap="RdBu_r"
    )
    fig.suptitle(f"AROME reprojection correction test | {ref_time}")
    cbar1 = fig.colorbar(temp_image, ax=axes[:2], orientation="horizontal", fraction=0.05, pad=0.08)
    cbar1.set_label("2 m temperature")
    cbar2 = fig.colorbar(diff_image, ax=axes[2], orientation="horizontal", fraction=0.05, pad=0.08)
    cbar2.set_label("Temperature difference")
    correction_file = report_dir / f"arome_current_vs_corrected_t{arome_index:03d}.png"
    fig.savefig(correction_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: source distance
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    distance_image = ax.imshow(source_distance_km, extent=extent, origin="upper", interpolation="nearest")
    if borders is not None:
        borders.boundary.plot(ax=ax, linewidth=0.8, color="black", zorder=10)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_title("Distance from target centre to nearest native AROME point")
    ax.set_xlabel("EPSG:3035 x [m]")
    ax.set_ylabel("EPSG:3035 y [m]")
    fig.colorbar(distance_image, ax=ax, label="Distance [km]")
    distance_file = report_dir / f"arome_source_distance_t{arome_index:03d}.png"
    fig.savefig(distance_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: orientation diagnostic
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), constrained_layout=True)
    temp_image = plot_field(axes[0], era5_nn, extent, "ERA5 nearest-neighbour upscale", vmin, vmax, borders)
    plot_field(axes[1], current_arome, extent, "Current AROME as stored", vmin, vmax, borders)
    plot_field(axes[2], np.flipud(current_arome), extent, "Current AROME vertically flipped\n(diagnostic only)", vmin, vmax, borders)
    plot_field(axes[3], corrected_arome, extent, "Corrected AROME from lon/lat", vmin, vmax, borders)
    fig.suptitle("Orientation and geolocation diagnostic")
    cbar = fig.colorbar(temp_image, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08)
    cbar.set_label("2 m temperature")
    orientation_file = report_dir / f"arome_orientation_and_correction_t{arome_index:03d}.png"
    fig.savefig(orientation_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

    report = {
        "era5_file": str(era5_file.resolve()),
        "current_processed_arome_file": str(arome_file.resolve()),
        "raw_arome_file": str(raw_arome_file.resolve()),
        "era5_sample_count": len(era5_samples),
        "processed_arome_sample_count": len(arome_samples),
        "era5_index": era5_index,
        "arome_index": arome_index,
        "era5_ref_time": str(era5_sample.get("ref_time")),
        "processed_arome_ref_time": str(arome_sample.get("ref_time")),
        "raw_arome_valid_time": str(raw_valid_time),
        "era5_shape": list(era5.shape),
        "era5_upscaled_shape": list(era5_nn.shape),
        "current_arome_shape": list(current_arome.shape),
        "corrected_arome_shape": list(corrected_arome.shape),
        "lowres_bounds": list(low_bounds),
        "highres_bounds": list(high_bounds),
        "bounds_match": bool(np.allclose(low_bounds, high_bounds)),
        "target_crs": cfg["target_crs"],
        "nearest_source_distance_km": {
            "min": float(np.nanmin(source_distance_km)),
            "mean": float(np.nanmean(source_distance_km)),
            "max": float(np.nanmax(source_distance_km)),
        },
        "current_arome_stats": {
            "min": float(np.nanmin(current_arome)),
            "max": float(np.nanmax(current_arome)),
            "mean": float(np.nanmean(current_arome)),
            "nan_count": int(np.isnan(current_arome).sum()),
        },
        "corrected_arome_stats": {
            "min": float(np.nanmin(corrected_arome)),
            "max": float(np.nanmax(corrected_arome)),
            "mean": float(np.nanmean(corrected_arome)),
            "nan_count": int(np.isnan(corrected_arome).sum()),
        },
        "corrected_minus_current_arome": {
            "min": float(np.nanmin(correction_difference)),
            "max": float(np.nanmax(correction_difference)),
            "mean": float(np.nanmean(correction_difference)),
            "rmse": float(np.sqrt(np.nanmean(correction_difference**2))),
        },
        "comparison_plot": str(comparison_file.resolve()),
        "correction_plot": str(correction_file.resolve()),
        "source_distance_plot": str(distance_file.resolve()),
        "orientation_plot": str(orientation_file.resolve()),
    }

    report_file = report_dir / f"reprojection_corrected_test_t{arome_index:03d}.json"
    with report_file.open("w") as f:
        json.dump(report, f, indent=2)

    print("\nValidation completed.")
    print("ERA5 shape           :", era5.shape)
    print("Current AROME shape  :", current_arome.shape)
    print("Corrected AROME shape:", corrected_arome.shape)
    print("ERA5 time            :", era5_sample.get("ref_time"))
    print("Processed AROME time :", arome_sample.get("ref_time"))
    print("Raw AROME valid time :", raw_valid_time)
    print("Bounds               :", high_bounds)
    print(
        "Nearest source distance:",
        f"min={np.nanmin(source_distance_km):.4f} km,",
        f"mean={np.nanmean(source_distance_km):.4f} km,",
        f"max={np.nanmax(source_distance_km):.4f} km",
    )
    print("Saved comparison plot :", comparison_file)
    print("Saved correction plot :", correction_file)
    print("Saved distance plot   :", distance_file)
    print("Saved orientation plot:", orientation_file)
    print("Saved JSON report     :", report_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare processed ERA5/AROME and test corrected AROME remapping."
    )
    parser.add_argument("--config", required=True, help="Path to config_belgium.yaml")
    parser.add_argument("--time-index", type=int, default=0, help="AROME sample/raw-file index")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    run_validate_reprojection_plot(cfg, time_index=args.time_index)


if __name__ == "__main__":
    main()