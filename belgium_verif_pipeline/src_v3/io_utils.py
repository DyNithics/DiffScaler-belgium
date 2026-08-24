from __future__ import annotations
import io
from pathlib import Path
from typing import Any
import pandas as pd
import torch
import zstandard as zstd

def save_pt_zst(obj: Any, path: Path, level: int = 3) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    compressed = zstd.ZstdCompressor(level=level).compress(buffer.getvalue())
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    temporary.write_bytes(compressed)
    temporary.replace(path)

def load_pt_zst(path: Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    data = zstd.ZstdDecompressor().decompress(path.read_bytes())
    buffer = io.BytesIO(data)
    try:
        return torch.load(buffer, map_location="cpu", weights_only=False)
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location="cpu")

def normalize_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp

def validate_sample_list(obj: Any, dataset_name: str, expected_variables=None) -> list[dict]:
    if not isinstance(obj, list):
        raise TypeError(f"{dataset_name} must be list[dict], got {type(obj).__name__}.")
    if not obj:
        raise ValueError(f"{dataset_name} contains no samples.")
    previous = None
    for index, sample in enumerate(obj):
        if not isinstance(sample, dict):
            raise TypeError(f"{dataset_name} sample {index} is not a dict.")
        if "ref_time" not in sample:
            raise KeyError(f"{dataset_name} sample {index} has no ref_time.")
        timestamp = normalize_timestamp(sample["ref_time"])
        if previous is not None and timestamp <= previous:
            raise ValueError(f"{dataset_name} timestamps are not strictly increasing.")
        previous = timestamp
        if expected_variables:
            missing = [name for name in expected_variables if name not in sample]
            if missing:
                raise KeyError(f"{dataset_name} sample {index} is missing {missing}.")
    return obj

def timestamp_map(samples: list[dict], dataset_name: str):
    result = {}
    for sample in validate_sample_list(samples, dataset_name):
        timestamp = normalize_timestamp(sample["ref_time"])
        if timestamp in result:
            raise ValueError(f"Duplicate {dataset_name} timestamp: {timestamp}")
        result[timestamp] = sample
    return result
