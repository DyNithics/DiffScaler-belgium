from pathlib import Path
import json, numpy as np, rasterio
from affine import Affine
from rasterio.warp import reproject,Resampling
from .static_utils import load_grid,summary
from .plotting import plot_raster_array,plot_nan_mask

def process_dem(cfg,paths):
    g=load_grid(paths)["highres"]; srcp=Path(cfg["static_inputs"]["copernicus_dem"]); h,w=int(g["height"]),int(g["width"]); tr=Affine(*g["transform"][:6]); a=np.full((h,w),np.nan,np.float32)
    with rasterio.open(srcp) as s:
        x=s.read(1).astype(np.float32)
        if s.nodata is not None: x[x==s.nodata]=np.nan
        reproject(x,a,src_transform=s.transform,src_crs=s.crs,dst_transform=tr,dst_crs=g["crs"],resampling=Resampling.bilinear,src_nodata=np.nan,dst_nodata=np.nan)
    print("DEM target shape:", a.shape)
    print("Finite pixels:", np.isfinite(a).sum(), "/", a.size)
    print("NaN pixels:", np.isnan(a).sum())
    print("NaN fraction:", np.isnan(a).mean())
    print("Finite min/max:", np.nanmin(a), np.nanmax(a))

    if not np.isfinite(a).all():
        raise ValueError("DEM contains non-finite values")
    
    if not np.isfinite(a).all(): raise ValueError("DEM contains non-finite values")
    with rasterio.open(paths.dem_file,"w",driver="GTiff",height=h,width=w,count=1,dtype="float32",crs=g["crs"],transform=tr,nodata=None,compress="deflate") as d: d.write(a,1)
    r=paths.reports_dir/"dem"; plot_raster_array(a,r/"dem.png","Belgium DEM 2 km EPSG:3035"); plot_nan_mask(a,r/"dem_nan_mask.png","DEM NaN mask")
    s=summary(paths.dem_file); s.update(min=float(a.min()),max=float(a.max()),mean=float(a.mean()),nan_count=int(np.isnan(a).sum())); (r/"dem_summary.json").write_text(json.dumps(s,indent=2))
    print("Saved DEM:",paths.dem_file)
