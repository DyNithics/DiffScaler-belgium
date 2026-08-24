from __future__ import annotations

import io
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import zstandard as zstd


SCRIPT_VERSION = "2026-07-29-v1"


def cfg_get(cfg: Any, dotted_key: str, default=None):
    current = cfg

    for part in dotted_key.split("."):
        if isinstance(current, dict):
            if part not in current:
                return default
            current = current[part]
        else:
            if not hasattr(current, part):
                return default
            current = getattr(current, part)

    return current


def resolve_pipeline_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_data_root(cfg: dict) -> Path:
    configured = (
        cfg_get(cfg, "paths.data", None)
        or cfg_get(cfg, "paths.data_dir", None)
        or cfg_get(cfg, "data_dir", None)
    )

    pipeline_root = resolve_pipeline_root()

    if configured:
        path = Path(configured).expanduser()
        return (
            path.resolve()
            if path.is_absolute()
            else (pipeline_root / path).resolve()
        )

    processed = cfg_get(cfg, "paths.processed", None)

    if processed:
        path = Path(processed).expanduser()
        if not path.is_absolute():
            path = pipeline_root / path
        return path.resolve().parent

    return (pipeline_root / "data").resolve()


def resolve_inside(root: Path, value: Any) -> Path:
    text = str(value)

    if text.startswith("./"):
        text = text[2:]

    path = Path(text).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (root / path).resolve()


def load_pt_zst(path: Path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"PT.ZST file not found: {path}")

    decompressed = zstd.ZstdDecompressor().decompress(
        path.read_bytes()
    )
    buffer = io.BytesIO(decompressed)

    try:
        return torch.load(
            buffer,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location="cpu")


def save_pt_zst(obj, path: Path, compression_level: int = 3):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    buffer = io.BytesIO()
    torch.save(obj, buffer)

    compressed = zstd.ZstdCompressor(
        level=compression_level
    ).compress(buffer.getvalue())

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(compressed)
    temporary.replace(path)


def normalize_time(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)

    return timestamp


def object_to_timestamp_map(
    obj,
    dataset_name: str,
) -> dict[pd.Timestamp, dict]:
    """
    Convert normalized pipeline objects into timestamp -> sample mappings.

    Supported layouts:
      * list[dict] with ref_time
      * tuple[dict] with ref_time
      * timestamp-keyed dict
      * {"samples": [...]}, {"data": [...]}, {"records": [...]}
      * integer-hour dict only when its values contain ref_time
    """
    if isinstance(obj, dict):
        for wrapper in ("samples", "data", "records"):
            wrapped = obj.get(wrapper)
            if isinstance(wrapped, (list, tuple)):
                return object_to_timestamp_map(
                    wrapped,
                    dataset_name,
                )

    result: dict[pd.Timestamp, dict] = {}

    if isinstance(obj, (list, tuple)):
        for index, sample in enumerate(obj):
            if not isinstance(sample, dict):
                raise TypeError(
                    f"{dataset_name} sample {index} must be a dict, "
                    f"got {type(sample).__name__}."
                )

            if "ref_time" not in sample:
                raise KeyError(
                    f"{dataset_name} sample {index} has no ref_time."
                )

            timestamp = normalize_time(sample["ref_time"])

            if timestamp in result:
                raise ValueError(
                    f"Duplicate {dataset_name} timestamp: {timestamp}"
                )

            result[timestamp] = sample

        return result

    if not isinstance(obj, dict):
        raise TypeError(
            f"Unsupported {dataset_name} container type: "
            f"{type(obj).__name__}."
        )

    ignored = {
        "metadata",
        "attrs",
        "attributes",
        "grid",
        "crs",
        "bounds",
        "variables",
    }

    for key, value in obj.items():
        if str(key).lower() in ignored:
            continue

        if not isinstance(value, dict):
            raise TypeError(
                f"{dataset_name} entry {key!r} must contain a dict, "
                f"got {type(value).__name__}."
            )

        if "ref_time" in value:
            timestamp = normalize_time(value["ref_time"])
        else:
            try:
                timestamp = normalize_time(key)
            except Exception as exc:
                raise KeyError(
                    f"Cannot determine timestamp for {dataset_name} "
                    f"entry {key!r}. The value has no ref_time."
                ) from exc

        if timestamp in result:
            raise ValueError(
                f"Duplicate {dataset_name} timestamp: {timestamp}"
            )

        result[timestamp] = value

    if not result:
        raise ValueError(
            f"No timestamped samples found in {dataset_name}."
        )

    return result


def remove_ref_time(sample: dict) -> dict:
    """
    DiffScaler expects each selected hourly entry to be only a variable dict.
    """
    return {
        key: value
        for key, value in sample.items()
        if key != "ref_time"
    }


def selected_target_suffix(cfg: dict) -> str:
    highres_target = cfg_get(cfg, "highres.target", "2mT")
    target = str(highres_target).strip()

    if target == "2mT":
        return "2mT"

    if target.upper() == "UV":
        return "UV"

    if target.upper() == "TP":
        return "TP"

    raise ValueError(
        f"Unsupported high-resolution target for DiffScaler export: "
        f"{target!r}"
    )


def run_export_diffscaler_compatible(cfg: dict) -> None:
    """
    Export normalized pipeline data into the unchanged DiffScaler layout.

    DiffScaler's existing DownscalingDataset requires:
      * one PT.ZST file per day and resolution;
      * each file to be a dict keyed by integer hour;
      * metadata hour to be the time-of-day hour;
      * each selected entry to be a variable dictionary.

    This stage intentionally performs that conversion in the pipeline, so no
    DiffScaler source-code changes are required.
    """
    data_root = resolve_data_root(cfg)

    metadata_input_value = cfg_get(
        cfg,
        "normalize_inputs.metadata_out",
        "metadata/metadata_belgium_normalized.csv",
    )
    metadata_input = resolve_inside(
        data_root,
        metadata_input_value,
    )

    model_data_dir_value = cfg_get(
        cfg,
        "paths.model_data_normalized",
        None,
    )
    model_metadata_dir_value = cfg_get(
        cfg,
        "paths.model_metadata_dir",
        None,
    )

    if model_data_dir_value is None:
        raise KeyError(
            "Missing cfg['paths']['model_data_normalized']."
        )

    if model_metadata_dir_value is None:
        raise KeyError(
            "Missing cfg['paths']['model_metadata_dir']."
        )

    model_data_dir = Path(
        model_data_dir_value
    ).expanduser().resolve()
    model_metadata_dir = Path(
        model_metadata_dir_value
    ).expanduser().resolve()

    target_suffix = selected_target_suffix(cfg)

    print(
        f"\n========== Export DiffScaler-compatible data "
        f"({SCRIPT_VERSION}) =========="
    )
    print("Metadata input     :", metadata_input)
    print("Model data dir     :", model_data_dir)
    print("Model metadata dir :", model_metadata_dir)
    print("Target suffix      :", target_suffix)

    if not metadata_input.is_file():
        raise FileNotFoundError(
            f"Normalized metadata not found: {metadata_input}"
        )

    metadata = pd.read_csv(
        metadata_input,
        parse_dates=["ref_time"],
    )

    required = {
        "ref_time",
        "files_path_low",
        "files_path_high",
        "hour",
    }
    missing = required - set(metadata.columns)

    if missing:
        raise KeyError(
            f"Metadata is missing columns: {sorted(missing)}"
        )

    low_cache: dict[Path, dict[pd.Timestamp, dict]] = {}
    high_cache: dict[Path, dict[pd.Timestamp, dict]] = {}

    # Daily output dictionaries:
    # date -> {hour -> variable dictionary}
    daily_low: dict[str, dict[int, dict]] = defaultdict(dict)
    daily_high: dict[str, dict[int, dict]] = defaultdict(dict)

    output_rows = []

    for row_index, row in metadata.iterrows():
        timestamp = normalize_time(row["ref_time"])
        date_text = timestamp.strftime("%Y-%m-%d")
        hour = int(timestamp.hour)

        # Ensure the metadata hour remains consistent with DiffScaler indexing.
        if int(row["hour"]) != hour:
            print(
                f"WARNING: metadata row {row_index} hour={row['hour']} "
                f"does not match ref_time hour={hour}; using {hour}."
            )

        low_path = resolve_inside(
            data_root,
            row["files_path_low"],
        )
        high_path = resolve_inside(
            data_root,
            row["files_path_high"],
        )

        if low_path not in low_cache:
            low_cache[low_path] = object_to_timestamp_map(
                load_pt_zst(low_path),
                dataset_name=f"ERA5 file {low_path.name}",
            )

        if high_path not in high_cache:
            high_cache[high_path] = object_to_timestamp_map(
                load_pt_zst(high_path),
                dataset_name=f"high-resolution file {high_path.name}",
            )

        low_map = low_cache[low_path]
        high_map = high_cache[high_path]

        if timestamp not in low_map:
            raise KeyError(
                f"ERA5 timestamp {timestamp} not found in {low_path}."
            )

        if timestamp not in high_map:
            raise KeyError(
                f"High-resolution timestamp {timestamp} "
                f"not found in {high_path}."
            )

        if hour in daily_low[date_text]:
            raise ValueError(
                f"Duplicate ERA5 hour {hour} on {date_text}."
            )

        if hour in daily_high[date_text]:
            raise ValueError(
                f"Duplicate high-resolution hour {hour} on {date_text}."
            )

        daily_low[date_text][hour] = remove_ref_time(
            low_map[timestamp]
        )
        daily_high[date_text][hour] = remove_ref_time(
            high_map[timestamp]
        )

        low_filename = f"{date_text}_low.pt.zst"
        high_filename = (
            f"{date_text}_high_{target_suffix}.pt.zst"
        )

        output_rows.append(
            {
                "ref_time": timestamp,
                "files_path_low": (
                    f"./processed_normalized/{low_filename}"
                ),
                "files_path_high": (
                    f"./processed_normalized/{high_filename}"
                ),
                "hour": hour,
            }
        )

    model_data_dir.mkdir(parents=True, exist_ok=True)
    model_metadata_dir.mkdir(parents=True, exist_ok=True)

    for date_text in sorted(daily_low):
        low_output = (
            model_data_dir / f"{date_text}_low.pt.zst"
        )
        high_output = (
            model_data_dir
            / f"{date_text}_high_{target_suffix}.pt.zst"
        )

        save_pt_zst(
            dict(sorted(daily_low[date_text].items())),
            low_output,
        )
        save_pt_zst(
            dict(sorted(daily_high[date_text].items())),
            high_output,
        )

        print(
            f"{date_text}: wrote ERA5 hours "
            f"{sorted(daily_low[date_text])}"
        )
        print(
            f"{date_text}: wrote high-resolution hours "
            f"{sorted(daily_high[date_text])}"
        )

    output_metadata = pd.DataFrame(output_rows).sort_values(
        "ref_time"
    )
    metadata_output = (
        model_metadata_dir / metadata_input.name
    )
    output_metadata.to_csv(
        metadata_output,
        index=False,
    )

    print("\nDiffScaler-compatible export completed.")
    print("Daily files:", len(daily_low) * 2)
    print("Metadata rows:", len(output_metadata))
    print("Saved metadata:", metadata_output)
    print("\nMetadata preview:")
    print(output_metadata.head(10))