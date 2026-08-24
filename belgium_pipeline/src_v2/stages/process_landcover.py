import json
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import reproject, Resampling

from src_v2.common.raster import load_grid, raster_summary
from src_v2.common.validation import validate_crs, validate_shape, validate_resolution
from src_v2.common.plotting import plot_raster_array


def run_process_landcover(cfg):
    grid = load_grid(cfg)
    high = grid["highres"]

    height = high["height"]
    width = high["width"]
    crs = high["crs"]
    transform = Affine(*high["transform"])

    expected_classes = [int(v) for v in cfg["landcover"]["class_order"]]

    raw_path = Path(cfg["paths"]["copernicus_landcover"])
    static_dir = Path(cfg["paths"]["processed"]) / cfg["outputs"]["static_dir"]
    report_dir = Path(cfg["paths"]["reports"]) / "landcover"

    static_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    class_file = static_dir / cfg["outputs"]["landcover_class_tif"]
    onehot_file = static_dir / cfg["outputs"]["landcover_16band_tif"]

    dst = np.zeros((height, width), dtype=np.uint16)

    with rasterio.open(raw_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.nearest,
            dst_nodata=0,
        )

    classes, counts = np.unique(dst, return_counts=True)
    present_classes = [int(v) for v in classes if int(v) != 0]
    missing_classes = sorted(set(expected_classes) - set(present_classes))

    print(
        "Landcover class check:",
        {
            "expected_classes": expected_classes,
            "present_classes": present_classes,
            "missing_classes": missing_classes,
        },
    )

    if missing_classes and not cfg.get("allow_empty_landcover_bands", False):
        raise ValueError(
            f"Missing landcover classes after reprojection: {missing_classes}. "
            f"Either fix source/resampling or set allow_empty_landcover_bands: true."
        )

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint16",
        "crs": crs,
        "transform": transform,
        "nodata": 0,
        "compress": "deflate",
    }

    with rasterio.open(class_file, "w", **profile) as ds:
        ds.write(dst, 1)

    onehot = np.zeros((len(expected_classes), height, width), dtype=np.uint8)
    band_sums = {}

    for i, class_id in enumerate(expected_classes):
        onehot[i] = (dst == class_id).astype(np.uint8)
        band_sums[str(class_id)] = int(onehot[i].sum())

    onehot_profile = profile.copy()
    onehot_profile.update(
        {
            "count": len(expected_classes),
            "dtype": "uint8",
            "nodata": None,
        }
    )

    with rasterio.open(onehot_file, "w", **onehot_profile) as ds:
        ds.write(onehot)

    summary = raster_summary(class_file)

    summary["onehot_file"] = str(onehot_file)
    summary["band_order"] = expected_classes
    summary["band_sums"] = band_sums
    summary["missing_classes"] = missing_classes
    summary["classes"] = [int(v) for v in classes]
    summary["class_counts"] = {str(int(k)): int(v) for k, v in zip(classes, counts)}

    validate_crs(summary["crs"], cfg["target_crs"])
    validate_resolution(summary["resolution"], cfg["highres"]["resolution_m"])
    validate_shape(
        summary["height"],
        summary["width"],
        cfg["highres"]["height"],
        cfg["highres"]["width"],
    )

    plot_raster_array(
        dst,
        report_dir / "landcover_class_ids.png",
        title="Belgium landcover class IDs 2 km EPSG:3035",
    )

    for i, class_id in enumerate(expected_classes):
        plot_raster_array(
            onehot[i],
            report_dir / f"band_{i + 1:02d}_class_{class_id}.png",
            title=f"Landcover band {i + 1:02d}: class {class_id}",
        )

    report_file = report_dir / "landcover_class_summary.json"

    with open(report_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved landcover class raster:", class_file)
    print("Saved landcover 16-band raster:", onehot_file)
    print("Saved report:", report_file)