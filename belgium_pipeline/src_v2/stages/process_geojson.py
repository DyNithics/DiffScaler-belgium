import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box
from pyproj import Transformer


def run_process_geojson(cfg):
    lon_min, lat_min, lon_max, lat_max = cfg["bbox_wgs84"]
    target_crs = cfg["target_crs"]

    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)

    xs, ys = transformer.transform(
        [lon_min, lon_min, lon_max, lon_max],
        [lat_min, lat_max, lat_min, lat_max],
    )

    geom = box(min(xs), min(ys), max(xs), max(ys))

    gdf = gpd.GeoDataFrame(
        {"name": ["belgium_bbox_domain"]},
        geometry=[geom],
        crs=target_crs,
    )

    out_file = (
        Path(cfg["paths"]["processed"])
        / cfg["outputs"]["static_dir"]
        / cfg["outputs"]["geojson"]
    )

    report_dir = Path(cfg["paths"]["reports"]) / "geojson"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    gdf.to_file(out_file, driver="GeoJSON")

    summary = {
        "output": str(out_file),
        "crs": str(gdf.crs),
        "features": int(len(gdf)),
        "bounds": [float(v) for v in gdf.total_bounds],
        "source": "created_from_bbox_wgs84",
        "bbox_wgs84": cfg["bbox_wgs84"],
    }

    report_file = report_dir / "geojson_summary.json"
    with open(report_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved GeoJSON:", out_file)
    print("Saved report:", report_file)