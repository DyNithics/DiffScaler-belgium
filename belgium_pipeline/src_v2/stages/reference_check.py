from pathlib import Path
import json
import rasterio
from src_v2.common.config import metadata_path


def inspect_tif(path):
    with rasterio.open(path) as src:
        return {
            "crs": str(src.crs),
            "height": src.height,
            "width": src.width,
            "bands": src.count,
            "resolution": [float(src.res[0]), float(src.res[1])],
            "bounds": [
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            ],
        }


def run_reference_check(cfg):
    report = {}

    for name, path in cfg["reference_files"].items():
        p = Path(path)
        info = {
            "path": str(p),
            "exists": p.exists(),
        }

        if not p.exists():
            raise FileNotFoundError(f"Missing reference file: {p}")

        if p.suffix.lower() in [".tif", ".tiff"]:
            info.update(inspect_tif(p))

        report[name] = info

    out_file = metadata_path(cfg, "diffscaler_reference_check.json")
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)

    print("Saved reference check:", out_file)

    for name, info in report.items():
        print(name, "OK:", info["path"])