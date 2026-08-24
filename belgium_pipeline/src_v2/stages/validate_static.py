import json
from pathlib import Path

import numpy as np
import rasterio

from src_v2.common.raster import raster_summary
from src_v2.common.validation import validate_crs, validate_shape, validate_resolution, validate_band_count, validate_finite


def check_raster(path, cfg, expected_bands):
    summary = raster_summary(path)

    validate_crs(summary["crs"], cfg["target_crs"])
    validate_resolution(summary["resolution"], cfg["highres"]["resolution_m"])
    validate_shape(summary["height"], summary["width"], cfg["highres"]["height"], cfg["highres"]["width"])
    validate_band_count(summary["bands"], expected_bands)

    with rasterio.open(path) as src:
        arr = src.read()
        validate_finite(arr.astype(float), path.name)

    return summary


def run_validate_static(cfg):
    static_dir = Path(cfg["paths"]["processed"]) / cfg["outputs"]["static_dir"]

    files = {
        "dem": (static_dir / cfg["outputs"]["dem_tif"], 1),
        "latitude": (static_dir / cfg["outputs"]["latitude_tif"], 1),
        "landcover_16band": (static_dir / cfg["outputs"]["landcover_16band_tif"], 16),
    }

    report = {}

    for name, (path, bands) in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing static file: {path}")
        report[name] = check_raster(path, cfg, bands)

    out_file = Path(cfg["paths"]["reports"]) / "static_validation.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)

    print("Static validation passed.")
    print("Saved:", out_file)