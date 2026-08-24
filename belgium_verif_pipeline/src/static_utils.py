from __future__ import annotations
import json, numpy as np, rasterio

def load_grid(paths): return json.loads(paths.grid_file.read_text(encoding="utf-8"))
def summary(path):
    with rasterio.open(path) as s:
        return {"path":str(path),"crs":str(s.crs),"height":s.height,"width":s.width,"bands":s.count,"resolution":[float(s.res[0]),float(s.res[1])],"bounds":[float(s.bounds.left),float(s.bounds.bottom),float(s.bounds.right),float(s.bounds.top)],"dtype":s.dtypes[0]}
def validate(path,cfg,bands):
    x=summary(path); shape=(int(cfg["highres"]["height"]),int(cfg["highres"]["width"])); res=float(cfg["highres"]["resolution_m"])
    if x["crs"]!=cfg["domain"]["target_crs"]: raise ValueError(f"CRS mismatch: {path}")
    if (x["height"],x["width"])!=shape: raise ValueError(f"Shape mismatch: {path}")
    if not np.allclose(x["resolution"],[res,res]): raise ValueError(f"Resolution mismatch: {path}")
    if x["bands"]!=bands: raise ValueError(f"Band mismatch: {path}")
    with rasterio.open(path) as s:
        if not np.isfinite(s.read().astype(float)).all(): raise ValueError(f"Non-finite values: {path}")
    return x
