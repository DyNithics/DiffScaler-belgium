from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject

from .plotting import plot_raster_array
from .static_utils import load_grid, summary


ORIGINAL_DIFFSCALER_CLASS_ORDER = [
    20, 30, 40, 50, 60, 70, 80, 90,
    111, 114, 115, 116, 124, 125, 126, 200,
]


def process_landcover(cfg, paths):
    grid = load_grid(paths)["highres"]
    h, w = int(grid["height"]), int(grid["width"])
    transform = Affine(*grid["transform"][:6])

    classes = [int(value) for value in cfg["landcover"]["class_order"]]
    if classes != ORIGINAL_DIFFSCALER_CLASS_ORDER:
        raise ValueError(
            "Land-cover channel semantics changed. Expected exactly: "
            f"{ORIGINAL_DIFFSCALER_CLASS_ORDER}; got {classes}."
        )

    class_ids = np.zeros((h, w), dtype=np.uint16)
    source_path = Path(cfg["static_inputs"]["copernicus_landcover"])

    with rasterio.open(source_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=class_ids,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=grid["crs"],
            resampling=Resampling.nearest,
            dst_nodata=0,
        )

    present = sorted(int(value) for value in np.unique(class_ids) if int(value) != 0)
    missing_model_classes = sorted(set(classes) - set(present))
    non_model_classes = sorted(set(present) - set(classes))

    # Always keep all 16 pretrained-model channels. Missing classes become zero bands.
    onehot = np.stack([(class_ids == class_id).astype(np.uint8) for class_id in classes])
    coverage = onehot.sum(axis=0)

    if np.any(coverage > 1):
        raise ValueError("Land-cover one-hot bands overlap, which should be impossible.")

    common = dict(
        driver="GTiff",
        height=h,
        width=w,
        crs=grid["crs"],
        transform=transform,
        compress="deflate",
    )

    with rasterio.open(
        paths.landcover_class_file,
        "w",
        **common,
        count=1,
        dtype="uint16",
        nodata=0,
    ) as dst:
        dst.write(class_ids, 1)

    with rasterio.open(
        paths.landcover_onehot_file,
        "w",
        **common,
        count=len(classes),
        dtype="uint8",
        nodata=None,
    ) as dst:
        dst.write(onehot)

    report_dir = paths.reports_dir / "landcover"
    plot_raster_array(
        class_ids,
        report_dir / "landcover_class_ids.png",
        f"{cfg['domain']['name']} land-cover class IDs",
    )

    report = summary(paths.landcover_class_file)
    report.update(
        onehot_file=str(paths.landcover_onehot_file),
        band_order=classes,
        present_source_classes=present,
        missing_model_classes=missing_model_classes,
        non_model_source_classes=non_model_classes,
        zero_band_classes=[classes[i] for i in range(len(classes)) if int(onehot[i].sum()) == 0],
        band_sums={str(class_id): int(onehot[i].sum()) for i, class_id in enumerate(classes)},
        represented_pixels=int((coverage == 1).sum()),
        unrepresented_pixels=int((coverage == 0).sum()),
        overlapping_pixels=int((coverage > 1).sum()),
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "landcover_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Land-cover band order:", classes)
    print("Missing model classes (zero bands):", missing_model_classes)
    print("Source classes not represented by model channels:", non_model_classes)
    print("Unrepresented pixels:", int((coverage == 0).sum()))
    print("Saved landcover:", paths.landcover_onehot_file)
