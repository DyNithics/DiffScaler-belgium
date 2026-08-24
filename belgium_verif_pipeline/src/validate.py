from __future__ import annotations
import json
import pickle
import pandas as pd
from .io_utils import load_pt_zst, normalize_timestamp, validate_sample_list
from .paths import PipelinePaths

def validate_pipeline(cfg: dict, paths: PipelinePaths):
    report = {"targets": {}}
    era5 = validate_sample_list(load_pt_zst(paths.era5_processed), "ERA5")
    era5_times = [normalize_timestamp(sample["ref_time"]) for sample in era5]

    for target in cfg["highres"]["targets"]:
        high = validate_sample_list(load_pt_zst(paths.cerra_processed(target)), f"CERRA {target}")
        high_times = [normalize_timestamp(sample["ref_time"]) for sample in high]
        if era5_times != high_times:
            raise ValueError(f"ERA5/CERRA {target} timestamp mismatch.")

        metadata = pd.read_csv(paths.metadata(target), parse_dates=["ref_time"])
        metadata_norm = pd.read_csv(paths.metadata(target, True), parse_dates=["ref_time"])
        with paths.normalization(target).open("rb") as handle:
            normalization = pickle.load(handle)
        if len(metadata) != len(era5) or len(metadata_norm) != len(era5):
            raise ValueError(f"Metadata row count mismatch for {target}.")
        expected_indices = list(range(len(era5)))
        for name, dataframe in (
            ("metadata", metadata),
            ("normalized metadata", metadata_norm),
        ):
            actual_indices = dataframe["hour"].astype(int).tolist()
            if actual_indices != expected_indices:
                raise ValueError(
                    f"{name.capitalize()} sample indices are invalid for {target}: "
                    f"expected {expected_indices}, got {actual_indices}."
                )
        if int(normalization["n_timesteps"]) != len(era5):
            raise ValueError(f"Normalization timestep mismatch for {target}.")

        report["targets"][target] = {
            "timesteps": len(era5),
            "first": str(era5_times[0]),
            "last": str(era5_times[-1]),
            "hours": sorted({timestamp.hour for timestamp in era5_times}),
            "metadata": str(paths.metadata(target)),
            "normalized_metadata": str(paths.metadata(target, True)),
            "normalization": str(paths.normalization(target)),
        }

    output = paths.reports_dir / "pipeline_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Pipeline validation passed.")
    print("Saved:", output)
    return output
