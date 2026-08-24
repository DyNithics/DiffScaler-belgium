import json,geopandas as gpd
from shapely.geometry import box
from pyproj import Transformer

def process_geojson(cfg,paths):
    a,b,c,d=cfg["domain"]["bbox_wgs84"]; crs=cfg["domain"]["target_crs"]; t=Transformer.from_crs("EPSG:4326",crs,always_xy=True); xs,ys=t.transform([a,a,c,c],[b,d,b,d]); g=gpd.GeoDataFrame({"name":["belgium_bbox_domain"]},geometry=[box(min(xs),min(ys),max(xs),max(ys))],crs=crs); g.to_file(paths.borders_file,driver="GeoJSON"); (paths.reports_dir/"geojson_summary.json").write_text(json.dumps({"output":str(paths.borders_file),"crs":str(g.crs),"features":len(g),"bounds":[float(x) for x in g.total_bounds]},indent=2)); print("Saved GeoJSON:",paths.borders_file)
