import rasterio
import numpy as np

files = {
    "DEM": (
        "/home/nshettigar/projects/DiffScaler-belgium/"
        "belgium_verif_pipeline/data/processed/static/"
        "italy_28122014_dem_2km_epsg3035.tif"
    ),

    "Latitude": (
        "/home/nshettigar/projects/DiffScaler-belgium/"
        "belgium_verif_pipeline/data/processed/static/"
        "italy_28122014_latitude_2km_epsg3035.tif"
    ),

    "Landcover": (
        "/home/nshettigar/projects/DiffScaler-belgium/"
        "belgium_verif_pipeline/data/processed/static/"
        "italy_28122014_landcover_16band_2km_epsg3035.tif"
    ),
}

for name, path in files.items():

    with rasterio.open(path) as src:
        a = src.read()

        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)

        print("shape :", a.shape)
        print("bounds:", src.bounds)
        print("CRS   :", src.crs)
        print("transform:", src.transform)

        if a.shape[0] == 1:

            x = a[0]
            finite = np.isfinite(x)

            print("min :", x[finite].min())
            print("max :", x[finite].max())
            print("mean:", x[finite].mean())
            print("std :", x[finite].std())
            print("NaN :", np.isnan(x).sum())

        else:

            for i in range(a.shape[0]):
                b = a[i]

                print(
                    f"band {i+1:02d}: "
                    f"min={b.min():.4f} "
                    f"max={b.max():.4f} "
                    f"mean={b.mean():.6f} "
                    f"sum={b.sum():.0f}"
                )