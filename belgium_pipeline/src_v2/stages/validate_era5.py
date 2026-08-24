import io
import json
from pathlib import Path

import torch
import zstandard as zstd


def load_pt_zst(path):
    data = zstd.ZstdDecompressor().decompress(Path(path).read_bytes())
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def run_validate_era5(cfg):
    path = (
        Path(cfg["paths"]["processed"])
        / cfg["outputs"]["lowres_dir"]
        / cfg["outputs"]["era5_lowres_ptzst"]
    )

    obj = load_pt_zst(path)

    expected_shape = (cfg["lowres"]["height"], cfg["lowres"]["width"])
    expected_keys = [
        "ref_time",
        "PMSL", "2mT", "dp2mT", "U10", "SNDPT", "V10",
        "Q850", "SST", "SSRadIn", "T850", "TP", "U850", "V850", "W850",
    ]

    if not isinstance(obj, list):
        raise TypeError("ERA5 object is not a list.")

    if len(obj) == 0:
        raise ValueError("ERA5 object is empty.")

    report = {
        "path": str(path),
        "timesteps": len(obj),
        "variables": {},
    }

    for i, item in enumerate(obj):
        if list(item.keys()) != expected_keys:
            raise ValueError(f"Wrong keys at timestep {i}: {list(item.keys())}")

        for key in expected_keys:
            if key == "ref_time":
                continue

            arr = item[key]

            if tuple(arr.shape) != expected_shape:
                raise ValueError(f"{key} wrong shape at timestep {i}: {arr.shape}")

            if arr.dtype != torch.float32:
                raise TypeError(f"{key} wrong dtype at timestep {i}: {arr.dtype}")

            if key != "SST" and not torch.isfinite(arr).all():
                raise ValueError(f"{key} has NaN/Inf at timestep {i}")

            finite = arr[torch.isfinite(arr)]

            stats = report["variables"].setdefault(
                key,
                {"min": float("inf"), "max": float("-inf")}
            )

            if finite.numel() > 0:
                stats["min"] = min(stats["min"], float(finite.min()))
                stats["max"] = max(stats["max"], float(finite.max()))

    out_file = Path(cfg["paths"]["reports"]) / "era5_validation.json"

    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)

    print("ERA5 validation passed.")
    print("Saved:", out_file)