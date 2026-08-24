from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
from .paths import PipelinePaths, VALID_TARGETS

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

    required = {"project_name", "output_root", "raw_inputs", "domain", "lowres", "highres", "dates"}
    missing = required.difference(cfg)
    if missing:
        raise KeyError(f"Configuration is missing: {sorted(missing)}")

    paths = PipelinePaths(resolve_path(cfg["output_root"], config_file))
    paths.ensure_directories()

    labels = {
        "era5_single_levels": "ERA5 single-level GRIB",
        "era5_pressure_850": "ERA5 pressure-level GRIB",
        "cerra": "CERRA GRIB",
    }
    resolved = {}
    for key, label in labels.items():
        if key not in cfg["raw_inputs"]:
            raise KeyError(f"Missing raw_inputs.{key}")
        path = resolve_path(cfg["raw_inputs"][key], config_file)
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
        resolved[key] = str(path)
    cfg["raw_inputs"] = resolved

    targets = cfg["highres"].get("targets", ["2mT", "UV"])
    if not isinstance(targets, list):
        targets = [targets]
    targets = list(dict.fromkeys(str(value) for value in targets))
    invalid = set(targets).difference(VALID_TARGETS)
    if invalid:
        raise ValueError(f"Invalid high-resolution targets: {sorted(invalid)}")
    cfg["highres"]["targets"] = targets
    return cfg, paths
