import argparse
from src_v2.common.config import load_config, ensure_pipeline_dirs
from src_v2.stages.grid import run_grid
from src_v2.stages.inventory import run_inventory
from src_v2.stages.reference_check import run_reference_check
from src_v2.stages.plot_grid import run_plot_grid
from src_v2.stages.process_dem import run_process_dem
from src_v2.stages.process_latitude import run_process_latitude
from src_v2.stages.process_landcover import run_process_landcover
from src_v2.stages.process_geojson import run_process_geojson
from src_v2.stages.validate_static import run_validate_static
from src_v2.stages.process_era5_lowres import run_process_era5_lowres
from src_v2.stages.download_era5 import run_download_era5
from src_v2.stages.process_arome_highres import run_process_arome_highres
from src_v2.stages.validate_arome import run_validate_arome
from src_v2.stages.create_metadata import run_create_metadata
from src_v2.stages.create_normalization import run_create_normalization
from src_v2.stages.validate_era5 import run_validate_era5 
from src_v2.stages.normalize_inputs import run_normalize_inputs
from src_v2.stages.download_cerra import run_download_cerra
from src_v2.stages.process_cerra_highres import run_process_cerra_highres
from src_v2.stages.export_diffscaler_compatible import run_export_diffscaler_compatible

def run_setup(cfg):
    print("========== Pipeline Setup ==========")
    run_grid(cfg)
    run_inventory(cfg)
    run_reference_check(cfg)
    run_plot_grid(cfg)
    print("====================================")
    print("Setup completed successfully.")

def run_static(cfg):
    run_process_dem(cfg)
    run_process_latitude(cfg)
    run_process_landcover(cfg)
    run_process_geojson(cfg)

STAGES = {
    "setup": run_setup,
    "grid": run_grid,
    "inventory": run_inventory,
    "reference_check": run_reference_check,
    "plot_grid": run_plot_grid,
    "process_dem": run_process_dem,
    "process_latitude": run_process_latitude,
    "process_landcover": run_process_landcover,
    "process_geojson": run_process_geojson,
    "static": run_static,
    "validate_static": run_validate_static,
    "download_era5": run_download_era5,
    "process_era5_lowres": run_process_era5_lowres,
    "validate_era5": run_validate_era5,
    "process_arome_highres": run_process_arome_highres,
    "validate_arome": run_validate_arome,
    "download_cerra": run_download_cerra,
    "process_cerra_highres": run_process_cerra_highres,
    "create_metadata": run_create_metadata,
    "create_normalization": run_create_normalization,
    "normalize_inputs": run_normalize_inputs,
    "export_diffscaler_compatible": run_export_diffscaler_compatible,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_belgium.yaml")
    parser.add_argument("--stage", required=True, choices=list(STAGES))
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_pipeline_dirs(cfg)

    STAGES[args.stage](cfg)


if __name__ == "__main__":
    main()