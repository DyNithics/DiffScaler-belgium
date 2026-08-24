from __future__ import annotations

import io
import json
import pickle
from pathlib import Path
from typing import Any

import torch
import zstandard as zstd

from src_v2.common.highres_source import get_highres_source, get_processed_highres_file
from src_v2.common.highres_target import get_highres_target, get_highres_targets

SCRIPT_VERSION = "2026-08-04-multitarget-v1"


def load_pt_zst(path: Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PT.ZST file not found: {path}")
    decompressed = zstd.ZstdDecompressor().decompress(path.read_bytes())
    buffer = io.BytesIO(decompressed)
    try:
        return torch.load(buffer, map_location="cpu", weights_only=False)
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location="cpu")


def normalize_time_string(value: Any) -> str:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    text = str(value).strip().replace("T", " ").rstrip("Z")
    if "." in text:
        text = text.split(".", 1)[0]
    return text


def validate_samples(samples, dataset_name, expected_variables=None):
    if not isinstance(samples, list):
        raise TypeError(
            f"{dataset_name} data must be list[dict], got {type(samples).__name__}."
        )
    if not samples:
        raise ValueError(f"{dataset_name} contains no samples.")
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise TypeError(f"{dataset_name} sample {index} is not a dict.")
        if "ref_time" not in sample:
            raise KeyError(f"{dataset_name} sample {index} has no ref_time.")
        if expected_variables:
            missing = [var for var in expected_variables if var not in sample]
            if missing:
                raise KeyError(f"{dataset_name} sample {index} is missing {missing}.")
    return samples


def align_samples_by_time(low_samples, high_samples, highres_label):
    low_map = {normalize_time_string(sample["ref_time"]): sample for sample in low_samples}
    high_map = {normalize_time_string(sample["ref_time"]): sample for sample in high_samples}
    if set(low_map) != set(high_map):
        raise ValueError(
            f"ERA5 and {highres_label} timestamps differ.\n"
            f"Missing from {highres_label}: {sorted(set(low_map)-set(high_map))[:10]}\n"
            f"Missing from ERA5: {sorted(set(high_map)-set(low_map))[:10]}"
        )
    ordered_times = sorted(low_map)
    return (
        [low_map[timestamp] for timestamp in ordered_times],
        [high_map[timestamp] for timestamp in ordered_times],
    )


def stack_var(samples, key):
    tensors = []
    for index, sample in enumerate(samples):
        if key not in sample:
            raise KeyError(f"Variable {key!r} missing from sample {index}.")
        value = sample[key]
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        value = value.to(torch.float32)
        if value.ndim < 2:
            raise ValueError(
                f"Variable {key!r} sample {index} has invalid shape {tuple(value.shape)}."
            )
        tensors.append(value)
    return torch.stack(tensors, dim=0)


def mean_std(x: torch.Tensor) -> dict[str, float]:
    x = x.to(torch.float32)
    finite = torch.isfinite(x)
    if not finite.any():
        raise ValueError("No finite values available for statistics.")
    valid = x[finite]
    return {
        "mean": float(valid.mean()),
        "std": float(valid.std(unbiased=False) + 1e-8),
    }


def normalization_filename(source: str, target: str) -> str:
    return f"normalization_era5_{source}_{target}_belgium.pkl"


def run_create_normalization_for_target(cfg, source, target_name):
    target = get_highres_target(cfg, target_name)
    target_kind = str(target["kind"])
    highres_vars = list(target["variables"])
    paths = cfg["paths"]
    outputs = cfg["outputs"]
    processed = Path(paths["processed"]).expanduser().resolve()

    low_file = (
        processed
        / str(outputs["lowres_dir"])
        / str(outputs["era5_lowres_ptzst"])
    ).resolve()
    high_file = get_processed_highres_file(cfg, target_kind)

    print("\nCreating normalization")
    print("Source   :", source.upper())
    print("Target   :", target_kind)
    print("Variables:", highres_vars)
    print("ERA5     :", low_file)
    print("High-res :", high_file)

    low = validate_samples(load_pt_zst(low_file), "ERA5")
    high = validate_samples(load_pt_zst(high_file), source.upper(), highres_vars)
    low, high = align_samples_by_time(low, high, source.upper())
    low_vars = [key for key in low[0] if key != "ref_time"]

    normalization = {
        "lowres": {},
        "highres": {},
        "n_timesteps": len(high),
        "highres_source": source,
        "selected_highres_kind": target_kind,
        "selected_highres_vars": highres_vars,
        "lowres_vars": low_vars,
        "lowres_file": str(low_file),
        "highres_file": str(high_file),
    }

    for variable in low_vars:
        normalization["lowres"][variable] = mean_std(stack_var(low, variable))
    for variable in highres_vars:
        normalization["highres"][variable] = mean_std(stack_var(high, variable))

    out_file = processed / normalization_filename(source, target_kind)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("wb") as file_handle:
        pickle.dump(normalization, file_handle)

    report_file = (
        Path(paths["reports"]).expanduser().resolve()
        / f"normalization_summary_era5_{source}_{target_kind}.json"
    )
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(normalization, indent=2), encoding="utf-8")

    print("Saved normalization:", out_file)
    print("Saved report       :", report_file)
    return out_file


def run_create_normalization(cfg: dict) -> None:
    source = get_highres_source(cfg)
    targets = get_highres_targets(cfg)
    print(f"\n========== Create normalization ({SCRIPT_VERSION}) ==========")
    print("Source :", source.upper())
    print("Targets:", targets)

    outputs = [
        run_create_normalization_for_target(cfg, source, target_name)
        for target_name in targets
    ]

    print("\nNormalization creation completed.")
    for output in outputs:
        print("Saved:", output)