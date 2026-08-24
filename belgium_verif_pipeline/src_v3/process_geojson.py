from __future__ import annotations

import json

import geopandas as gpd
from shapely.geometry import box

from .static_utils import load_grid


def process_geojson(cfg, paths):
    # Plot the FINAL model domain, not the original requested bbox.
    grid = load_grid(paths)["highres"]
    xmin, ymin, xmax, ymax = map(float, grid["bounds"])

    gdf = gpd.GeoDataFrame(
        {"name": [f"{cfg['domain']['name']}_model_domain"]},
        geometry=[box(xmin, ymin, xmax, ymax)],
        crs=grid["crs"],
    )
    gdf.to_file(paths.borders_file, driver="GeoJSON")

    report = {
        "output": str(paths.borders_file),
        "crs": str(gdf.crs),
        "features": len(gdf),
        "bounds": [float(value) for value in gdf.total_bounds],
        "note": "Bounds represent the final model-compatible grid, which may be slightly larger than the requested WGS84 bbox.",
    }
    (paths.reports_dir / "geojson_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("Saved GeoJSON:", paths.borders_file)
