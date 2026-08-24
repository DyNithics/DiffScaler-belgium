import json
from pathlib import Path
import rasterio


def load_grid(cfg):
    grid_file = Path(cfg["paths"]["metadata"]) / cfg["outputs"]["grid_json"]
    with open(grid_file, "r") as f:
        return json.load(f)


def raster_summary(path):
    with rasterio.open(path) as src:
        return {
            "path": str(path),
            "crs": str(src.crs),
            "height": src.height,
            "width": src.width,
            "bands": src.count,
            "resolution": [float(src.res[0]), float(src.res[1])],
            "bounds": [
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            ],
            "dtype": src.dtypes[0],
        }