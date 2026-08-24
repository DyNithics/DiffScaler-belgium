from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd

from src_v2.common.highres_target import get_highres_target


def load_pt_zst(path: Path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"PT.ZST file not found: {path}"
        )

    compressed = path.read_bytes()
    decompressed = (
        zstd.ZstdDecompressor()
        .decompress(compressed)
    )

    try:
        return torch.load(
            io.BytesIO(decompressed),
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            io.BytesIO(decompressed),
            map_location="cpu",
        )


def check_dataset(
    path: Path,
    expected_vars: list[str],
    expected_shape: tuple[int, int],
) -> dict:
    obj = load_pt_zst(path)

    if not isinstance(obj, list):
        raise TypeError(
            f"Expected a list in {path}, got {type(obj)}"
        )

    if not obj:
        raise ValueError(
            f"Dataset is empty: {path}"
        )

    report = {
        "file": str(path),
        "n_samples": len(obj),
        "expected_vars": expected_vars,
        "expected_shape": list(expected_shape),
        "variables": {},
    }

    previous_time = None

    for index, sample in enumerate(obj):
        if not isinstance(sample, dict):
            raise TypeError(
                f"Sample {index} is not a dict: {type(sample)}"
            )

        if "ref_time" not in sample:
            raise KeyError(
                f"Sample {index} is missing ref_time."
            )

        current_time = str(sample["ref_time"])

        if previous_time is not None and current_time <= previous_time:
            raise ValueError(
                "AROME timestamps are not strictly increasing.\n"
                f"Previous: {previous_time}\n"
                f"Current : {current_time}"
            )

        previous_time = current_time

        for var in expected_vars:
            if var not in sample:
                raise KeyError(
                    f"Sample {index} is missing variable '{var}'. "
                    f"Available keys: {list(sample.keys())}"
                )

            value = sample[var]

            if torch.is_tensor(value):
                arr = (
                    value.detach()
                    .cpu()
                    .numpy()
                )
            else:
                arr = np.asarray(value)

            if arr.shape != expected_shape:
                raise ValueError(
                    f"{var} sample {index} has shape {arr.shape}, "
                    f"expected {expected_shape}."
                )

            if not np.isfinite(arr).all():
                n_bad = int(
                    np.size(arr)
                    - np.isfinite(arr).sum()
                )

                raise ValueError(
                    f"{var} sample {index} contains "
                    f"{n_bad} non-finite values."
                )

    for var in expected_vars:
        values = []

        for sample in obj:
            value = sample[var]

            if torch.is_tensor(value):
                arr = (
                    value.detach()
                    .cpu()
                    .numpy()
                )
            else:
                arr = np.asarray(value)

            values.append(
                arr.astype(np.float32).ravel()
            )

        joined = np.concatenate(values)

        report["variables"][var] = {
            "min": float(joined.min()),
            "max": float(joined.max()),
            "mean": float(joined.mean()),
            "std": float(joined.std()),
        }

    report["first_ref_time"] = str(
        obj[0]["ref_time"]
    )
    report["last_ref_time"] = str(
        obj[-1]["ref_time"]
    )

    return report


def run_validate_arome(cfg: dict) -> None:
    target = get_highres_target(cfg)

    target_kind = target["kind"]
    expected_vars = target["variables"]
    output_key = target["output_config_key"]

    highres_file = (
        Path(cfg["paths"]["processed"])
        / cfg["outputs"]["highres_dir"]
        / cfg["outputs"][output_key]
    )

    expected_shape = (
        int(cfg["highres"]["height"]),
        int(cfg["highres"]["width"]),
    )

    print(
        "Selected high-resolution target:",
        target_kind,
    )
    print(
        "Expected variables:",
        expected_vars,
    )
    print(
        "Validating file:",
        highres_file,
    )

    report = check_dataset(
        path=highres_file,
        expected_vars=expected_vars,
        expected_shape=expected_shape,
    )

    report["selected_target"] = target_kind

    report_file = (
        Path(cfg["paths"]["reports"])
        / "arome"
        / "arome_validation.json"
    )

    report_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with report_file.open("w") as f:
        json.dump(
            report,
            f,
            indent=2,
        )

    print("\nAROME validation completed.")
    print("Samples:", report["n_samples"])
    print("First time:", report["first_ref_time"])
    print("Last time :", report["last_ref_time"])
    print("Shape     :", expected_shape)

    for var, stats in report["variables"].items():
        print(
            f"{var}: "
            f"min={stats['min']:.4f}, "
            f"max={stats['max']:.4f}, "
            f"mean={stats['mean']:.4f}, "
            f"std={stats['std']:.4f}"
        )

    print("Saved report:", report_file)