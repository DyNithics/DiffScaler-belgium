from __future__ import annotations

import json

from .static_utils import validate


def validate_static(cfg, paths):
    report = {
        "dem": validate(paths.dem_file, paths, 1),
        "latitude": validate(paths.latitude_file, paths, 1),
        "landcover_16band": validate(paths.landcover_onehot_file, paths, 16),
    }

    if not paths.borders_file.is_file():
        raise FileNotFoundError(paths.borders_file)

    report["borders"] = {"path": str(paths.borders_file)}
    output = paths.reports_dir / "static_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Static validation passed.")
    print("Saved:", output)
    return output
