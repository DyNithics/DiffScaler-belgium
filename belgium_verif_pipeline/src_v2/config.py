from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import PipelinePaths, VALID_TARGETS


ORIGINAL_DIFFSCALER_LANDCOVER_ORDER = [
    20, 30, 40, 50, 60, 70, 80, 90,
    111, 114, 115, 116, 124, 125, 126, 200,
]


def resolve_path(value: str | Path, config_file: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config_file.parent / path).resolve()


def load_config(config_file: str | Path) -> tuple[dict[str, Any], PipelinePaths]:
    config_file = Path(config_file).expanduser().resolve()
    if not config_file.is_file():
        raise FileNotFoundError(config_file)

    with config_file.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    if not isinstance(cfg, dict):
        raise TypeError("Configuration must be a YAML mapping.")

    required = {
        "project_name",
        "output_root",
        "raw_inputs",
        "domain",
        "lowres",
        "highres",
        "dates",
        "static_inputs",
        "landcover",
    }
    missing = required.difference(cfg)
    if missing:
        raise KeyError(f"Configuration is missing: {sorted(missing)}")

    domain = cfg["domain"]
    if not isinstance(domain, dict):
        raise TypeError("domain must be a YAML mapping.")
    if "bbox_wgs84" not in domain or "target_crs" not in domain:
        raise KeyError("domain must contain bbox_wgs84 and target_crs.")
    if len(domain["bbox_wgs84"]) != 4:
        raise ValueError("domain.bbox_wgs84 must be [lon_min, lat_min, lon_max, lat_max].")
    domain.setdefault("name", "domain")

    low_res = float(cfg["lowres"]["resolution_m"])
    high_res = float(cfg["highres"]["resolution_m"])
    if low_res <= 0 or high_res <= 0:
        raise ValueError("Grid resolutions must be positive.")

    ratio = low_res / high_res
    expected_ratio = int(cfg.get("model_grid", {}).get("expected_scale_factor", 8))
    if abs(ratio - expected_ratio) > 1e-9:
        raise ValueError(
            f"DiffScaler requires low/high resolution ratio {expected_ratio}, "
            f"but got {low_res}/{high_res}={ratio}."
        )

    multiple = int(cfg.get("model_grid", {}).get("lowres_multiple", 4))
    if multiple < 1:
        raise ValueError("model_grid.lowres_multiple must be >= 1.")
    cfg.setdefault("model_grid", {})
    cfg["model_grid"]["expected_scale_factor"] = expected_ratio
    cfg["model_grid"]["lowres_multiple"] = multiple
    cfg["model_grid"].setdefault("source_padding_degrees", 0.5)

    targets = cfg["highres"].get("targets", ["2mT", "UV"])
    if not isinstance(targets, list):
        targets = [targets]
    targets = list(dict.fromkeys(str(value) for value in targets))
    invalid = set(targets).difference(VALID_TARGETS)
    if invalid:
        raise ValueError(f"Invalid high-resolution targets: {sorted(invalid)}")
    cfg["highres"]["targets"] = targets

    landcover = cfg["landcover"]
    if not isinstance(landcover, dict):
        raise TypeError("landcover must be a YAML mapping containing class_order.")
    classes = [int(value) for value in landcover.get("class_order", [])]
    if classes != ORIGINAL_DIFFSCALER_LANDCOVER_ORDER:
        raise ValueError(
            "landcover.class_order must exactly match the original DiffScaler order: "
            f"{ORIGINAL_DIFFSCALER_LANDCOVER_ORDER}. Got {classes}."
        )
    cfg["allow_empty_landcover_bands"] = True

    # Resolve all external input files once here.
    labels = {
        "era5_single_levels": "ERA5 single-level GRIB",
        "era5_pressure_850": "ERA5 pressure-level GRIB",
        "cerra": "CERRA GRIB",
    }
    resolved_raw: dict[str, str] = {}
    for key, label in labels.items():
        if key not in cfg["raw_inputs"]:
            raise KeyError(f"Missing raw_inputs.{key}")
        path = resolve_path(cfg["raw_inputs"][key], config_file)
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
        resolved_raw[key] = str(path)
    cfg["raw_inputs"] = resolved_raw

    static_labels = {
        "copernicus_dem": "Copernicus DEM",
        "copernicus_landcover": "Copernicus land-cover raster",
    }
    resolved_static: dict[str, str] = {}
    for key, label in static_labels.items():
        if key not in cfg["static_inputs"]:
            raise KeyError(f"Missing static_inputs.{key}")
        path = resolve_path(cfg["static_inputs"][key], config_file)
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
        resolved_static[key] = str(path)
    cfg["static_inputs"] = resolved_static

    paths = PipelinePaths(
        root=resolve_path(cfg["output_root"], config_file),
        domain_name=str(domain["name"]),
    )
    paths.ensure_directories()

    return cfg, paths
