from __future__ import annotations
import json
import pickle
import torch
from .io_utils import load_pt_zst, normalize_timestamp, validate_sample_list
from .paths import PipelinePaths

TARGET_VARIABLES = {"2mT": ["2mT"], "UV": ["U10", "V10"]}

def stack(samples, key):
    values = []
    for index, sample in enumerate(samples):
        if key not in sample:
            raise KeyError(f"{key!r} missing from sample {index}")
        value = sample[key]
        values.append(value.to(torch.float32) if torch.is_tensor(value) else torch.as_tensor(value, dtype=torch.float32))
    return torch.stack(values, dim=0)

def statistics(tensor):
    valid = tensor[torch.isfinite(tensor)]
    if not valid.numel():
        raise ValueError("No finite values for normalization.")
    return {
        "mean": float(valid.mean()),
        "std": float(valid.std(unbiased=False) + 1e-8),
    }

def create_normalization(cfg: dict, paths: PipelinePaths, target: str):
    low = validate_sample_list(load_pt_zst(paths.era5_processed), "ERA5")
    high = validate_sample_list(
        load_pt_zst(paths.cerra_processed(target)),
        f"CERRA {target}",
        TARGET_VARIABLES[target],
    )
    low_map = {normalize_timestamp(x["ref_time"]): x for x in low}
    high_map = {normalize_timestamp(x["ref_time"]): x for x in high}
    if set(low_map) != set(high_map):
        raise ValueError(f"ERA5 and CERRA {target} timestamps differ.")

    ordered = sorted(low_map)
    low = [low_map[timestamp] for timestamp in ordered]
    high = [high_map[timestamp] for timestamp in ordered]
    low_vars = [key for key in low[0] if key != "ref_time"]
    high_vars = TARGET_VARIABLES[target]

    normalization = {
        "lowres": {name: statistics(stack(low, name)) for name in low_vars},
        "highres": {name: statistics(stack(high, name)) for name in high_vars},
        "n_timesteps": len(ordered),
        "highres_source": "cerra",
        "selected_highres_kind": target,
        "selected_highres_vars": high_vars,
        "lowres_vars": low_vars,
        "lowres_file": str(paths.era5_processed),
        "highres_file": str(paths.cerra_processed(target)),
    }
    output = paths.normalization(target)
    with output.open("wb") as handle:
        pickle.dump(normalization, handle)
    (paths.reports_dir / f"normalization_{target}.json").write_text(
        json.dumps(normalization, indent=2), encoding="utf-8"
    )
    print("Saved normalization:", output)
    return output
