from __future__ import annotations
import argparse
from pathlib import Path
from collections.abc import Callable
from src.config import load_config
from src.create_metadata import create_metadata
from src.create_normalization import create_normalization
from src.grid import create_grid
from src.normalize_data import normalize_data
from src.process_cerra import process_cerra
from src.process_dem import process_dem
from src.process_latitude import process_latitude
from src.process_landcover import process_landcover
from src.process_geojson import process_geojson
from src.validate_static import validate_static
from src.process_era5 import process_era5
from src.validate import validate_pipeline
from src.export_to_diffscaler import export_to_diffscaler

STAGE_NAMES = [
    "grid",
    "dem",
    "latitude",
    "landcover",
    "geojson",
    "validate_static",
    "era5",
    "cerra",
    "metadata",
    "normalization",
    "normalize",
    "validate",
    "export",
]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--from-stage", choices=STAGE_NAMES, default="grid")
    parser.add_argument("--to-stage", choices=STAGE_NAMES, default="validate")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg, paths = load_config(args.config)
    targets = list(cfg["highres"]["targets"])
    stages: list[tuple[str, Callable[[], object], Callable[[], bool]]] = [
        ("grid", lambda: create_grid(cfg, paths), lambda: paths.grid_file.is_file()),
        ("dem", lambda: process_dem(cfg, paths), lambda: paths.dem_file.is_file()),
        ("latitude", lambda: process_latitude(cfg, paths), lambda: paths.latitude_file.is_file()),
        ("landcover", lambda: process_landcover(cfg, paths), lambda: paths.landcover_onehot_file.is_file()),
        ("geojson", lambda: process_geojson(cfg, paths), lambda: paths.borders_file.is_file()),
        ("validate_static", lambda: validate_static(cfg, paths), lambda: (paths.reports_dir / "static_validation.json").is_file()),
        ("era5", lambda: process_era5(cfg, paths), lambda: paths.era5_processed.is_file()),
        ("cerra", lambda: process_cerra(cfg, paths), lambda: all(paths.cerra_processed(t).is_file() for t in targets)),
        ("metadata", lambda: [create_metadata(cfg, paths, t) for t in targets], lambda: all(paths.metadata(t).is_file() for t in targets)),
        ("normalization", lambda: [create_normalization(cfg, paths, t) for t in targets], lambda: all(paths.normalization(t).is_file() for t in targets)),
        ("normalize", lambda: [normalize_data(cfg, paths, t) for t in targets], lambda: all(paths.normalized_lowres.is_file() and paths.normalized_highres(t).is_file() and paths.metadata(t, True).is_file() for t in targets)),
        ("validate", lambda: validate_pipeline(cfg, paths), lambda: (paths.reports_dir / "pipeline_validation.json").is_file()),
        ("export", lambda: export_to_diffscaler(cfg, paths), lambda: all([(Path(cfg["diffscaler_export_root"]) / "processed_normalized" / "lowres" / "ERA5_lowres_norm_verif.pt.zst").is_file(), (Path(cfg["diffscaler_export_root"]) / "processed_normalized" / "highres" / "CERRA_highres_2mT_norm_verif.pt.zst").is_file(), (Path(cfg["diffscaler_export_root"]) / "processed_normalized" / "highres" / "CERRA_highres_UV_norm_verif.pt.zst").is_file(), (Path(cfg["diffscaler_export_root"]) / "grid_definition.json").is_file(), (Path(cfg["diffscaler_export_root"]) / "static_var" / paths.dem_file.name).is_file(), (Path(cfg["diffscaler_export_root"]) / "static_var" / paths.latitude_file.name).is_file(), (Path(cfg["diffscaler_export_root"]) / "static_var" / paths.landcover_onehot_file.name).is_file()])),
    ]
    start, end = STAGE_NAMES.index(args.from_stage), STAGE_NAMES.index(args.to_stage)
    if end < start:
        raise ValueError("--to-stage must not precede --from-stage.")
    for name, function, complete in stages[start:end+1]:
        print("\n" + "=" * 78)
        print("Running stage:", name)
        print("=" * 78)
        if complete() and not args.overwrite:
            print("Skipping existing stage output. Use --overwrite to rerun.")
            continue
        function()

if __name__ == "__main__":
    main()
