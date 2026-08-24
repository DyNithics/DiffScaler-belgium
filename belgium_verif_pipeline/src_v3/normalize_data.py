from __future__ import annotations
import pickle
import numpy as np
import pandas as pd
import torch
from .io_utils import load_pt_zst, save_pt_zst, validate_sample_list
from .paths import PipelinePaths

LOWRES_VARS = [
    "PMSL", "2mT", "dp2mT", "U10", "SNDPT", "V10", "Q850",
    "SST", "SSRadIn", "T850", "TP", "U850", "V850", "W850",
]
TARGET_VARIABLES = {"2mT": ["2mT"], "UV": ["U10", "V10"]}

def normalize_value(value, mean, std):
    is_tensor = torch.is_tensor(value)
    array = value.detach().cpu().numpy() if is_tensor else np.asarray(value)
    result = ((array.astype(np.float32) - mean) / std).astype(np.float32)
    return torch.as_tensor(result, dtype=value.dtype) if is_tensor else result

def normalize_samples(samples, values, group, variables):
    output = []
    for sample in samples:
        normalized = dict(sample)
        for variable in variables:
            stats = values[group][variable]
            normalized[variable] = normalize_value(
                sample[variable], float(stats["mean"]), float(stats["std"])
            )
        output.append(normalized)
    return output

def normalize_data(cfg: dict, paths: PipelinePaths, target: str):
    with paths.normalization(target).open("rb") as handle:
        normalization = pickle.load(handle)
    low = validate_sample_list(load_pt_zst(paths.era5_processed), "ERA5", LOWRES_VARS)
    high_vars = TARGET_VARIABLES[target]
    high = validate_sample_list(
        load_pt_zst(paths.cerra_processed(target)), f"CERRA {target}", high_vars
    )
    save_pt_zst(
        normalize_samples(low, normalization, "lowres", LOWRES_VARS),
        paths.normalized_lowres,
    )
    save_pt_zst(
        normalize_samples(high, normalization, "highres", high_vars),
        paths.normalized_highres(target),
    )

    metadata = pd.read_csv(paths.metadata(target), parse_dates=["ref_time"])
    metadata["files_path_low"] = "./" + paths.normalized_lowres.relative_to(paths.data).as_posix()
    metadata["files_path_high"] = "./" + paths.normalized_highres(target).relative_to(paths.data).as_posix()
    metadata.to_csv(paths.metadata(target, normalized=True), index=False)
    print("Saved normalized ERA5:", paths.normalized_lowres)
    print("Saved normalized CERRA:", paths.normalized_highres(target))
    print("Saved normalized metadata:", paths.metadata(target, normalized=True))
    return paths.metadata(target, normalized=True)
