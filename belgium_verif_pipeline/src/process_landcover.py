from pathlib import Path
import json,numpy as np,rasterio
from affine import Affine
from rasterio.warp import reproject,Resampling
from .static_utils import load_grid,summary
from .plotting import plot_raster_array

def process_landcover(cfg,paths):
    g=load_grid(paths)["highres"]; h,w=int(g["height"]),int(g["width"]); tr=Affine(*g["transform"][:6]); classes=[int(x) for x in cfg["landcover"]["class_order"]]; ids=np.zeros((h,w),np.uint16)
    with rasterio.open(Path(cfg["static_inputs"]["copernicus_landcover"])) as s: reproject(rasterio.band(s,1),ids,src_transform=s.transform,src_crs=s.crs,dst_transform=tr,dst_crs=g["crs"],resampling=Resampling.nearest,dst_nodata=0)
    present=sorted(int(x) for x in np.unique(ids) if int(x)!=0); missing=sorted(set(classes)-set(present))
    if missing and not cfg.get("allow_empty_landcover_bands",False): raise ValueError(f"Missing landcover classes: {missing}")
    common=dict(driver="GTiff",height=h,width=w,crs=g["crs"],transform=tr,compress="deflate")
    with rasterio.open(paths.landcover_class_file,"w",**common,count=1,dtype="uint16",nodata=0) as d: d.write(ids,1)
    one=np.stack([(ids==c).astype(np.uint8) for c in classes])
    with rasterio.open(paths.landcover_onehot_file,"w",**common,count=len(classes),dtype="uint8",nodata=None) as d: d.write(one)
    r=paths.reports_dir/"landcover"; plot_raster_array(ids,r/"landcover_class_ids.png","Belgium landcover class IDs"); s=summary(paths.landcover_class_file); s.update(onehot_file=str(paths.landcover_onehot_file),band_order=classes,present_classes=present,missing_classes=missing,band_sums={str(c):int(one[i].sum()) for i,c in enumerate(classes)}); (r/"landcover_summary.json").write_text(json.dumps(s,indent=2)); print("Saved landcover:",paths.landcover_onehot_file)
