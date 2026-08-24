import json,numpy as np,rasterio
from affine import Affine
from pyproj import Transformer
from .static_utils import load_grid,summary
from .plotting import plot_raster_array,plot_nan_mask

def process_latitude(cfg,paths):
    g=load_grid(paths)["highres"]; h,w=int(g["height"]),int(g["width"]); tr=Affine(*g["transform"][:6]); rows,cols=np.meshgrid(np.arange(h),np.arange(w),indexing="ij"); xs,ys=rasterio.transform.xy(tr,rows,cols,offset="center"); _,lat=Transformer.from_crs(g["crs"],"EPSG:4326",always_xy=True).transform(np.asarray(xs),np.asarray(ys)); lat=np.asarray(lat,np.float32).reshape(h,w)
    with rasterio.open(paths.latitude_file,"w",driver="GTiff",height=h,width=w,count=1,dtype="float32",crs=g["crs"],transform=tr,nodata=None,compress="deflate") as d: d.write(lat,1)
    r=paths.reports_dir/"latitude"; plot_raster_array(lat,r/"latitude.png","Belgium latitude 2 km EPSG:3035"); plot_nan_mask(lat,r/"latitude_nan_mask.png","Latitude NaN mask"); s=summary(paths.latitude_file); s.update(min=float(lat.min()),max=float(lat.max()),mean=float(lat.mean()),nan_count=int(np.isnan(lat).sum())); (r/"latitude_summary.json").write_text(json.dumps(s,indent=2)); print("Saved latitude:",paths.latitude_file)
