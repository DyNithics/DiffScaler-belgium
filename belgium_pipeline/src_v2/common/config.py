from pathlib import Path
import yaml


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_pipeline_dirs(cfg):
    for key in ["data", "raw_cache", "intermediate", "processed", "metadata", "reports", "plots", "logs"]:
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)

    for sub in ["lowres", "highres", "static"]:
        Path(cfg["paths"]["processed"], sub).mkdir(parents=True, exist_ok=True)


def metadata_path(cfg, filename):
    return Path(cfg["paths"]["metadata"]) / filename


def report_path(cfg, filename):
    return Path(cfg["paths"]["reports"]) / filename


def processed_path(cfg, subdir, filename):
    return Path(cfg["paths"]["processed"]) / subdir / filename