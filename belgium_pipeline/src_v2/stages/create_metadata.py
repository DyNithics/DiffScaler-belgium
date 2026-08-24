from __future__ import annotations

import csv
import io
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


def validate_sample_list(samples, dataset_name, expected_variables=None):
    if not isinstance(samples, list):
        raise TypeError(
            f"{dataset_name} data must be list[dict], got {type(samples).__name__}."
        )
    if not samples:
        raise ValueError(f"{dataset_name} contains no samples.")

    previous_time = None
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise TypeError(f"{dataset_name} sample {index} is not a dict.")
        if "ref_time" not in sample:
            raise KeyError(f"{dataset_name} sample {index} has no ref_time.")

        current_time = normalize_time_string(sample["ref_time"])
        if previous_time is not None and current_time <= previous_time:
            raise ValueError(f"{dataset_name} timestamps are not strictly increasing.")
        previous_time = current_time

        if expected_variables:
            missing = [var for var in expected_variables if var not in sample]
            if missing:
                raise KeyError(
                    f"{dataset_name} sample {index} is missing {missing}. "
                    f"Available keys: {list(sample.keys())}"
                )
    return samples


def make_pipeline_relative_path(path: Path, data_root: Path) -> str:
    path = Path(path).resolve()
    data_root = Path(data_root).resolve()
    try:
        relative = path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(
            f"File is outside the pipeline data root.\nFile: {path}\nRoot: {data_root}"
        ) from exc
    return "./" + relative.as_posix()


def metadata_filename(source: str, target: str) -> str:
    return f"metadata_belgium_{source}_{target}.csv"


def run_create_metadata_for_target(cfg, source, target_name):
    target = get_highres_target(cfg, target_name)
    target_kind = str(target["kind"])
    selected_variables = list(target["variables"])

    paths = cfg.get("paths", {})
    outputs = cfg.get("outputs", {})
    processed_dir = Path(paths["processed"]).expanduser().resolve()
    metadata_dir = Path(paths["metadata"]).expanduser().resolve()
    metadata_dir.mkdir(parents=True, exist_ok=True)
    data_root = processed_dir.parent

    low_file = (
        processed_dir
        / str(outputs["lowres_dir"])
        / str(outputs["era5_lowres_ptzst"])
    ).resolve()
    high_file = get_processed_highres_file(cfg, target_kind)

    print("\nCreating metadata")
    print("Source   :", source.upper())
    print("Target   :", target_kind)
    print("Variables:", selected_variables)
    print("ERA5     :", low_file)
    print("High-res :", high_file)

    low_samples = validate_sample_list(load_pt_zst(low_file), "ERA5")
    high_samples = validate_sample_list(
        load_pt_zst(high_file), source.upper(), selected_variables
    )

    low_times = [normalize_time_string(sample["ref_time"]) for sample in low_samples]
    high_times = [normalize_time_string(sample["ref_time"]) for sample in high_samples]

    if low_times != high_times:
        low_set = set(low_times)
        high_set = set(high_times)
        raise ValueError(
            f"ERA5 and {source.upper()} timestamps differ for {target_kind}.\n"
            f"ERA5 samples: {len(low_times)}\n"
            f"High-res samples: {len(high_times)}\n"
            f"Missing from high-res: {sorted(low_set-high_set)[:10]}\n"
            f"Missing from ERA5: {sorted(high_set-low_set)[:10]}"
        )

    low_relative = make_pipeline_relative_path(low_file, data_root)
    high_relative = make_pipeline_relative_path(high_file, data_root)
    rows = [
        {
            "ref_time": timestamp,
            "files_path_low": low_relative,
            "files_path_high": high_relative,
            "hour": index,
        }
        for index, timestamp in enumerate(low_times)
    ]

    out_file = metadata_dir / metadata_filename(source, target_kind)
    with out_file.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=["ref_time", "files_path_low", "files_path_high", "hour"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", out_file)
    print("Rows :", len(rows))
    return out_file


def run_create_metadata(cfg: dict) -> None:
    source = get_highres_source(cfg)
    targets = get_highres_targets(cfg)
    print(f"\n========== Create metadata ({SCRIPT_VERSION}) ==========")
    print("Source :", source.upper())
    print("Targets:", targets)

    outputs = [
        run_create_metadata_for_target(cfg, source, target_name)
        for target_name in targets
    ]

    print("\nMetadata creation completed.")
    for output in outputs:
        print("Saved:", output)