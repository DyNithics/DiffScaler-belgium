from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


# ============================================================
# EDIT THESE TWO PATHS
# ============================================================

RAW_COPERNICUS = Path(
    "/mnt/c/Users/admin/CBRNALERT/data/copernicus_landcover/"
    "PROBAV_LC100_global_v3.0.1_2015-base_Discrete-Classification-map_EPSG-4326.tif"
)
DIFFSCALER_LANDCOVER = Path(
    "/home/nshettigar/projects/DiffScaler-main/data/static_var/land_cover_classes_2km_domain_trim_EPSG3035.tif"
)


# ============================================================
# Load original DiffScaler 16-band file
# ============================================================

with rasterio.open(DIFFSCALER_LANDCOVER) as ds:
    lc_main = ds.read()
    main_transform = ds.transform
    main_crs = ds.crs
    main_h = ds.height
    main_w = ds.width

print("=" * 80)
print("DIFFSCALER MAIN LAND COVER")
print("=" * 80)

print("shape     :", lc_main.shape)
print("CRS       :", main_crs)
print("transform :", main_transform)

if lc_main.shape[0] != 16:
    raise ValueError(
        f"Expected 16 bands, got {lc_main.shape[0]}"
    )


# ============================================================
# Convert the 16-band DiffScaler file into one band ID raster
#
# Result:
#   0  = no DiffScaler class
#   1  = DiffScaler band 1
#   ...
#   16 = DiffScaler band 16
# ============================================================

band_sum = lc_main.sum(axis=0)

if np.any(band_sum > 1):
    print(
        "WARNING: overlapping DiffScaler bands:",
        int((band_sum > 1).sum())
    )

main_band_id = np.zeros(
    (main_h, main_w),
    dtype=np.uint8
)

for i in range(16):
    main_band_id[lc_main[i] > 0] = i + 1


# ============================================================
# Reproject RAW Copernicus classes onto the exact
# DiffScaler-main 2-km grid
# ============================================================

raw_on_main_grid = np.zeros(
    (main_h, main_w),
    dtype=np.uint16
)

with rasterio.open(RAW_COPERNICUS) as src:

    print("\n" + "=" * 80)
    print("RAW COPERNICUS")
    print("=" * 80)

    print("source CRS      :", src.crs)
    print("source shape    :", (src.height, src.width))
    print("source transform:", src.transform)

    reproject(
        source=rasterio.band(src, 1),
        destination=raw_on_main_grid,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=main_transform,
        dst_crs=main_crs,
        resampling=Resampling.nearest,
        dst_nodata=0,
    )


# ============================================================
# Inspect all raw Copernicus classes
# ============================================================

raw_classes = sorted(
    int(v)
    for v in np.unique(raw_on_main_grid)
    if int(v) != 0
)

print("\nRaw classes found:")
print(raw_classes)


# ============================================================
# For every raw class:
#
# find which DiffScaler band(s) occupy those pixels.
# ============================================================

print("\n" + "=" * 80)
print("RAW CLASS -> DIFFSCALER BAND MAPPING")
print("=" * 80)

mapping = {}

for raw_class in raw_classes:

    mask = raw_on_main_grid == raw_class

    total = int(mask.sum())

    bands = main_band_id[mask]

    values, counts = np.unique(
        bands,
        return_counts=True
    )

    result = []

    for band, count in zip(values, counts):

        band = int(band)
        count = int(count)

        percentage = (
            100.0 * count / total
            if total > 0
            else 0.0
        )

        result.append(
            (
                band,
                count,
                percentage,
            )
        )

    mapping[raw_class] = result

    print(
        f"\nRAW CLASS {raw_class}"
        f"   pixels={total}"
    )

    for band, count, pct in result:

        if band == 0:
            label = "NO DIFFSCALER BAND"
        else:
            label = f"band {band:02d}"

        print(
            f"   -> {label:20s}"
            f" {count:8d}"
            f"  ({pct:6.2f} %)"
        )


# ============================================================
# Dominant mapping
#
# This is the most useful summary:
# assign each raw class to whichever DiffScaler band accounts
# for most of its pixels.
# ============================================================

print("\n" + "=" * 80)
print("DOMINANT MAPPING")
print("=" * 80)

dominant_mapping = {}

for raw_class, result in mapping.items():

    # Ignore band 0 for determining the dominant model band.
    valid = [
        x
        for x in result
        if x[0] != 0
    ]

    if not valid:

        dominant_mapping[raw_class] = None

        print(
            f"{raw_class:3d} -> NONE"
        )

        continue

    best = max(
        valid,
        key=lambda x: x[1]
    )

    band, count, pct = best

    dominant_mapping[raw_class] = band

    print(
        f"{raw_class:3d}"
        f" -> band {band:02d}"
        f"   ({pct:6.2f} %)"
    )


# ============================================================
# Check purity of the mapping
#
# If a raw class maps >95% to a single band, we can treat the
# relationship as very likely intentional.
# ============================================================

print("\n" + "=" * 80)
print("MAPPING CONFIDENCE")
print("=" * 80)

for raw_class, result in mapping.items():

    valid = [
        x for x in result
        if x[0] != 0
    ]

    if not valid:
        print(
            f"{raw_class:3d}: "
            "NO MODEL BAND"
        )
        continue

    best = max(
        valid,
        key=lambda x: x[1]
    )

    band, count, pct = best

    if pct >= 99:
        status = "VERY HIGH"
    elif pct >= 95:
        status = "HIGH"
    elif pct >= 80:
        status = "MEDIUM"
    else:
        status = "MIXED"

    print(
        f"{raw_class:3d}"
        f" -> band {band:02d}"
        f" : {pct:6.2f}%"
        f"   {status}"
    )


# ============================================================
# DiffScaler band populations
# ============================================================

print("\n" + "=" * 80)
print("DIFFSCALER BAND PIXEL COUNTS")
print("=" * 80)

for i in range(16):

    count = int(
        (lc_main[i] > 0).sum()
    )

    print(
        f"band {i+1:02d}: {count}"
    )