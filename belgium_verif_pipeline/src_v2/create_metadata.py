from __future__ import annotations
import pandas as pd
from .io_utils import load_pt_zst, normalize_timestamp, validate_sample_list
from .paths import PipelinePaths

TARGET_VARIABLES = {"2mT": ["2mT"], "UV": ["U10", "V10"]}

def relative_to_data(path, paths):
    return "./" + path.resolve().relative_to(paths.data.resolve()).as_posix()

def create_metadata(cfg: dict, paths: PipelinePaths, target: str):
    low = validate_sample_list(load_pt_zst(paths.era5_processed), "ERA5")
    high = validate_sample_list(
        load_pt_zst(paths.cerra_processed(target)),
        f"CERRA {target}",
        TARGET_VARIABLES[target],
    )
    low_times = [normalize_timestamp(sample["ref_time"]) for sample in low]
    high_times = [normalize_timestamp(sample["ref_time"]) for sample in high]
    if low_times != high_times:
        raise ValueError(
            f"ERA5 and CERRA {target} timestamps differ. "
            f"ERA5={len(low_times)}, CERRA={len(high_times)}"
        )
    dataframe = pd.DataFrame({
        "ref_time": low_times,
        "files_path_low": relative_to_data(paths.era5_processed, paths),
        "files_path_high": relative_to_data(paths.cerra_processed(target), paths),
        # DownscalingDataset uses this column as a list index, not as the
        # wall-clock hour. For three-hourly files the valid values are
        # therefore 0, 1, ..., N-1 rather than 0, 3, ..., 21.
        "hour": range(len(low_times)),
    })
    output = paths.metadata(target)
    dataframe.to_csv(output, index=False)
    print("Saved metadata:", output)
    return output
