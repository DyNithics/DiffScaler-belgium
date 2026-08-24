from __future__ import annotations

import io
import json
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import zstandard as zstd

from src_v2.common.highres_source import get_highres_source
from src_v2.common.highres_target import get_highres_target, get_highres_targets

SCRIPT_VERSION = "2026-08-04-multitarget-v1"

DEFAULT_LOW_RES_VARS_RAW_ORDER = [
    "PMSL", "2mT", "dp2mT", "U10", "SNDPT", "V10", "Q850",
    "SST", "SSRadIn", "T850", "TP", "U850", "V850", "W850",
]


def resolve_data_root(cfg: dict) -> Path:
    configured = (
        cfg.get("paths", {}).get("data")
        or cfg.get("paths", {}).get("data_dir")
        or cfg.get("data_dir")
    )
    pipeline_root = Path(__file__).resolve().parents[2]

    if configured:
        path = Path(configured).expanduser()
        return path.resolve() if path.is_absolute() else (pipeline_root / path).resolve()

    processed = cfg.get("paths", {}).get("processed")
    if processed:
        path = Path(processed).expanduser()
        if not path.is_absolute():
            path = pipeline_root / path
        return path.resolve().parent

    return (pipeline_root / "data").resolve()


def resolve_inside_data_root(data_root: Path, path_value: Any) -> Path:
    text = str(path_value)
    if text.startswith("./"):
        text = text[2:]
    path = Path(text).expanduser()
    return path.resolve() if path.is_absolute() else (data_root / path).resolve()


def make_relative_to_data_root(path: Path, data_root: Path) -> str:
    return "./" + Path(path).resolve().relative_to(Path(data_root).resolve()).as_posix()


def load_pt_zst(path: Path):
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


def save_pt_zst(obj: Any, path: Path, level: int = 3) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    compressed = zstd.ZstdCompressor(level=level).compress(buffer.getvalue())
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(compressed)
    temporary.replace(path)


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


def as_sample_list(obj: Any, dataset_name: str) -> list[dict]:
    if isinstance(obj, list):
        samples = list(obj)
    elif isinstance(obj, tuple):
        samples = list(obj)
    else:
        raise TypeError(
            f"{dataset_name} must be stored as list[dict], got {type(obj).__name__}."
        )

    if not samples:
        raise ValueError(f"{dataset_name} contains no samples.")

    previous = None
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise TypeError(f"{dataset_name} sample {index} is not a dict.")
        if "ref_time" not in sample:
            raise KeyError(f"{dataset_name} sample {index} has no ref_time.")
        current = normalize_time_string(sample["ref_time"])
        if previous is not None and current <= previous:
            raise ValueError(f"{dataset_name} timestamps are not strictly increasing.")
        previous = current
    return samples


def get_mean_std(norm_values, group, variable):
    if group not in norm_values:
        raise KeyError(f"Group {group!r} is missing from normalization file.")
    values = norm_values[group]

    if (
        isinstance(values, dict)
        and variable in values
        and isinstance(values[variable], dict)
    ):
        return float(values[variable]["mean"]), float(values[variable]["std"])

    if isinstance(values, dict) and "mean" in values and "std" in values:
        return float(values["mean"][variable]), float(values["std"][variable])

    raise KeyError(f"Could not find statistics for {group}/{variable}.")


def normalize_array(value, norm_values, group, variable):
    is_tensor = torch.is_tensor(value)
    array = (
        value.detach().cpu().numpy().astype(np.float32)
        if is_tensor
        else np.asarray(value, dtype=np.float32)
    )
    mean, std = get_mean_std(norm_values, group, variable)
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid standard deviation for {group}/{variable}: {std}")
    normalized = ((array - mean) / std).astype(np.float32)
    if is_tensor:
        return torch.as_tensor(normalized, dtype=value.dtype)
    return normalized


def normalize_samples(samples, norm_values, group, variables, dataset_name):
    normalized_samples = []
    for index, sample in enumerate(samples):
        missing = [variable for variable in variables if variable not in sample]
        if missing:
            raise KeyError(f"{dataset_name} sample {index} is missing {missing}.")

        normalized = dict(sample)
        for variable in variables:
            normalized[variable] = normalize_array(
                sample[variable], norm_values, group, variable
            )
        normalized_samples.append(normalized)
    return normalized_samples


def validate_normalized_samples(samples, variables, dataset_name):
    for index, sample in enumerate(samples):
        for variable in variables:
            value = sample[variable]
            array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
            if not np.isfinite(array).all():
                raise ValueError(
                    f"{dataset_name} sample {index}/{variable} contains non-finite values."
                )


def metadata_input_filename(source, target):
    return f"metadata_belgium_{source}_{target}.csv"


def metadata_output_filename(source, target):
    return f"metadata_belgium_{source}_{target}_normalized.csv"


def normalization_filename(source, target):
    return f"normalization_era5_{source}_{target}_belgium.pkl"


def normalized_output_path(raw_path, output_dir):
    return output_dir / raw_path.name.replace(".pt.zst", "_norm.pt.zst")


def copy_file_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def run_normalize_inputs(cfg: dict) -> None:
    source = get_highres_source(cfg)
    targets = get_highres_targets(cfg)
    data_root = resolve_data_root(cfg)

    print(f"\n========== Normalize inputs ({SCRIPT_VERSION}) ==========")
    print("Source :", source.upper())
    print("Targets:", targets)
    print("Data root:", data_root)

    normalize_cfg = cfg.get("normalize_inputs", {})
    lowres_vars = list(
        normalize_cfg.get("lowres_vars", DEFAULT_LOW_RES_VARS_RAW_ORDER)
    )

    output_lowres_dir = resolve_inside_data_root(
        data_root,
        normalize_cfg.get("output_lowres_dir", "processed_normalized/lowres"),
    )
    output_highres_dir = resolve_inside_data_root(
        data_root,
        normalize_cfg.get("output_highres_dir", "processed_normalized/highres"),
    )

    model_data_value = cfg.get("paths", {}).get("model_data_normalized")
    model_metadata_value = cfg.get("paths", {}).get("model_metadata_dir")
    model_data_dir = Path(model_data_value).expanduser().resolve() if model_data_value else None
    model_metadata_dir = (
        Path(model_metadata_value).expanduser().resolve()
        if model_metadata_value
        else None
    )

    low_norm_cache = {}
    processed_reports = []

    for target_name in targets:
        target = get_highres_target(cfg, target_name)
        target_kind = str(target["kind"])
        highres_vars = list(target["variables"])

        metadata_in = data_root / "metadata" / metadata_input_filename(source, target_kind)
        metadata_out = data_root / "metadata" / metadata_output_filename(source, target_kind)
        norm_file = data_root / "processed" / normalization_filename(source, target_kind)

        print("\nNormalizing target:", target_kind)
        print("Metadata input    :", metadata_in)
        print("Normalization file:", norm_file)

        if not metadata_in.is_file():
            raise FileNotFoundError(f"Metadata input not found: {metadata_in}")
        if not norm_file.is_file():
            raise FileNotFoundError(f"Normalization file not found: {norm_file}")

        with norm_file.open("rb") as file_handle:
            norm_values = pickle.load(file_handle)

        norm_source = str(norm_values.get("highres_source", source)).lower()
        norm_target = str(norm_values.get("selected_highres_kind", target_kind))
        if norm_source != source:
            raise ValueError(
                f"Normalization file source is {norm_source!r}, config selects {source!r}."
            )
        if norm_target != target_kind:
            raise ValueError(
                f"Normalization file target is {norm_target!r}, current target is {target_kind!r}."
            )

        metadata = pd.read_csv(metadata_in)
        required_columns = {"ref_time", "files_path_low", "files_path_high", "hour"}
        missing_columns = required_columns.difference(metadata.columns)
        if missing_columns:
            raise KeyError(f"Metadata lacks columns: {sorted(missing_columns)}")

        low_path_map = {}
        high_path_map = {}

        for relative in sorted(metadata["files_path_low"].dropna().unique()):
            raw_path = resolve_inside_data_root(data_root, relative)
            cache_key = str(raw_path.resolve())

            if cache_key not in low_norm_cache:
                raw_samples = as_sample_list(load_pt_zst(raw_path), "ERA5")
                normalized = normalize_samples(
                    raw_samples, norm_values, "lowres", lowres_vars, "ERA5"
                )
                validate_normalized_samples(normalized, lowres_vars, "ERA5")
                out_path = normalized_output_path(raw_path, output_lowres_dir)
                save_pt_zst(normalized, out_path)
                low_norm_cache[cache_key] = out_path

                if model_data_dir is not None:
                    copy_file_atomic(out_path, model_data_dir / out_path.name)
                print("Normalized ERA5:", out_path)

            low_path_map[relative] = make_relative_to_data_root(
                low_norm_cache[cache_key], data_root
            )

        for relative in sorted(metadata["files_path_high"].dropna().unique()):
            raw_path = resolve_inside_data_root(data_root, relative)
            raw_samples = as_sample_list(load_pt_zst(raw_path), source.upper())
            normalized = normalize_samples(
                raw_samples,
                norm_values,
                "highres",
                highres_vars,
                source.upper(),
            )
            validate_normalized_samples(normalized, highres_vars, source.upper())
            out_path = normalized_output_path(raw_path, output_highres_dir)
            save_pt_zst(normalized, out_path)

            if model_data_dir is not None:
                copy_file_atomic(out_path, model_data_dir / out_path.name)

            high_path_map[relative] = make_relative_to_data_root(out_path, data_root)
            print(f"Normalized {source.upper()} {target_kind}:", out_path)

        metadata_normalized = metadata.copy()
        metadata_normalized["files_path_low"] = metadata_normalized["files_path_low"].map(
            low_path_map
        )
        metadata_normalized["files_path_high"] = metadata_normalized[
            "files_path_high"
        ].map(high_path_map)

        if metadata_normalized["files_path_low"].isna().any():
            raise RuntimeError("Some low-resolution metadata paths were not mapped.")
        if metadata_normalized["files_path_high"].isna().any():
            raise RuntimeError("Some high-resolution metadata paths were not mapped.")

        metadata_out.parent.mkdir(parents=True, exist_ok=True)
        metadata_normalized.to_csv(metadata_out, index=False)

        if model_metadata_dir is not None:
            model_metadata_dir.mkdir(parents=True, exist_ok=True)
            model_metadata = metadata_normalized.copy()
            for column in ("files_path_low", "files_path_high"):
                model_metadata[column] = model_metadata[column].apply(
                    lambda value: "./processed_normalized/" + Path(str(value)).name
                )
            model_metadata.to_csv(model_metadata_dir / metadata_out.name, index=False)

        model_norm_dir_value = normalize_cfg.get("model_data_dir")
        if model_norm_dir_value:
            model_norm_dir = Path(model_norm_dir_value).expanduser().resolve()
            copy_file_atomic(norm_file, model_norm_dir / norm_file.name)

        report = {
            "script_version": SCRIPT_VERSION,
            "source": source,
            "target": target_kind,
            "highres_vars": highres_vars,
            "metadata_in": str(metadata_in),
            "metadata_out": str(metadata_out),
            "normalization_file": str(norm_file),
            "low_path_map": low_path_map,
            "high_path_map": high_path_map,
        }
        report_path = (
            data_root
            / "reports"
            / f"normalize_inputs_summary_{source}_{target_kind}.json"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        processed_reports.append(report_path)
        print("Saved normalized metadata:", metadata_out)
        print("Saved report:", report_path)

    print("\nNormalization completed for all targets.")
    for report in processed_reports:
        print("Saved:", report)