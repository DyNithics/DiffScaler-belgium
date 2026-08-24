from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import pandas as pd
from .io_utils import load_pt_zst, normalize_timestamp, save_pt_zst, timestamp_map
from .paths import PipelinePaths

def resolve_data_path(value: str, paths: PipelinePaths) -> Path:
    text = str(value)
    if text.startswith("./"):
        text = text[2:]
    path = Path(text)
    return path.resolve() if path.is_absolute() else (paths.data / path).resolve()

def without_ref_time(sample):
    return {key: value for key, value in sample.items() if key != "ref_time"}

def export_model_input(cfg: dict, paths: PipelinePaths, target: str):
    metadata = pd.read_csv(paths.metadata(target, normalized=True), parse_dates=["ref_time"])
    low_cache, high_cache = {}, {}
    daily_low, daily_high = defaultdict(dict), defaultdict(dict)
    rows = []

    for _, row in metadata.iterrows():
        timestamp = normalize_timestamp(row["ref_time"])
        date_text, hour = timestamp.strftime("%Y-%m-%d"), timestamp.hour
        low_path = resolve_data_path(row["files_path_low"], paths)
        high_path = resolve_data_path(row["files_path_high"], paths)
        if low_path not in low_cache:
            low_cache[low_path] = timestamp_map(load_pt_zst(low_path), f"ERA5 {low_path.name}")
        if high_path not in high_cache:
            high_cache[high_path] = timestamp_map(load_pt_zst(high_path), f"CERRA {high_path.name}")

        daily_low[date_text][hour] = without_ref_time(low_cache[low_path][timestamp])
        daily_high[date_text][hour] = without_ref_time(high_cache[high_path][timestamp])
        rows.append({
            "ref_time": timestamp,
            "files_path_low": f"./processed_normalized/{date_text}_low.pt.zst",
            "files_path_high": f"./processed_normalized/{date_text}_high_{target}.pt.zst",
            "hour": hour,
        })

    for date_text in sorted(daily_low):
        save_pt_zst(dict(sorted(daily_low[date_text].items())), paths.model_data(target) / f"{date_text}_low.pt.zst")
        save_pt_zst(dict(sorted(daily_high[date_text].items())), paths.model_data(target) / f"{date_text}_high_{target}.pt.zst")

    output_metadata = paths.model_metadata(target) / paths.metadata(target, True).name
    pd.DataFrame(rows).sort_values("ref_time").to_csv(output_metadata, index=False)
    print("Saved model metadata:", output_metadata)
    print("Daily pairs:", len(daily_low))
    return output_metadata
