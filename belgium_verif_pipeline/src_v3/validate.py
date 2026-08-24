from __future__ import annotations

import json
import pickle

import pandas as pd
import torch

from .io_utils import load_pt_zst, normalize_timestamp, validate_sample_list
from .paths import PipelinePaths


LOWRES_VARS = [
    "PMSL", "2mT", "dp2mT", "U10", "SNDPT", "V10", "Q850",
    "SST", "SSRadIn", "T850", "TP", "U850", "V850", "W850",
]
TARGET_VARIABLES = {"2mT": ["2mT"], "UV": ["U10", "V10"]}


def _shape(value):
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    return tuple(int(x) for x in tensor.shape[-2:])


def _validate_sample_shapes(samples, variables, expected_shape, label, allow_sst_nan=False):
    for sample_index, sample in enumerate(samples):
        for variable in variables:
            if variable not in sample:
                raise KeyError(f"{label} sample {sample_index} missing {variable}.")
            if _shape(sample[variable]) != expected_shape:
                raise ValueError(
                    f"{label} {variable} sample {sample_index} shape {_shape(sample[variable])} "
                    f"!= expected {expected_shape}."
                )
            tensor = sample[variable] if torch.is_tensor(sample[variable]) else torch.as_tensor(sample[variable])
            if variable == "SST" and allow_sst_nan:
                if torch.isinf(tensor).any():
                    raise ValueError(f"{label} SST contains infinity in sample {sample_index}.")
            elif not torch.isfinite(tensor).all():
                raise ValueError(f"{label} {variable} contains non-finite values in sample {sample_index}.")


def validate_pipeline(cfg: dict, paths: PipelinePaths):
    grid = json.loads(paths.grid_file.read_text(encoding="utf-8"))
    low_grid = grid["lowres"]
    high_grid = grid["highres"]
    ratio = int(grid["model_constraints"]["expected_scale_factor"])
    low_multiple = int(grid["model_constraints"]["lowres_multiple"])

    low_shape = (int(low_grid["height"]), int(low_grid["width"]))
    high_shape = (int(high_grid["height"]), int(high_grid["width"]))

    if high_shape != (low_shape[0] * ratio, low_shape[1] * ratio):
        raise ValueError(f"Grid ratio mismatch: low={low_shape}, high={high_shape}, ratio={ratio}")
    if low_shape[0] % low_multiple or low_shape[1] % low_multiple:
        raise ValueError(f"Low-res shape {low_shape} is not divisible by {low_multiple}.")

    era5 = validate_sample_list(load_pt_zst(paths.era5_processed), "ERA5", LOWRES_VARS)
    _validate_sample_shapes(
        era5,
        LOWRES_VARS,
        low_shape,
        "ERA5",
        allow_sst_nan=True,
    )
    era5_times = [normalize_timestamp(sample["ref_time"]) for sample in era5]

    report = {
        "domain": cfg["domain"]["name"],
        "grid": {
            "lowres_shape": list(low_shape),
            "highres_shape": list(high_shape),
            "scale_factor": ratio,
            "lowres_multiple": low_multiple,
            "unet_gan_upsampled_shape": [low_shape[0] * ratio, low_shape[1] * ratio],
            "unet_compatible": True,
            "gan_compatible": True,
            "ldm_compatible": True,
        },
        "targets": {},
    }

    for target in cfg["highres"]["targets"]:
        high_vars = TARGET_VARIABLES[target]
        high = validate_sample_list(
            load_pt_zst(paths.cerra_processed(target)),
            f"CERRA {target}",
            high_vars,
        )
        _validate_sample_shapes(high, high_vars, high_shape, f"CERRA {target}")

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

        # Also verify normalized files have exactly the same spatial contract.
        low_norm = validate_sample_list(load_pt_zst(paths.normalized_lowres), "Normalized ERA5", LOWRES_VARS)
        high_norm = validate_sample_list(
            load_pt_zst(paths.normalized_highres(target)),
            f"Normalized CERRA {target}",
            high_vars,
        )
        _validate_sample_shapes(low_norm, LOWRES_VARS, low_shape, "Normalized ERA5", allow_sst_nan=True)
        _validate_sample_shapes(high_norm, high_vars, high_shape, f"Normalized CERRA {target}")

        report["targets"][target] = {
            "timesteps": len(era5),
            "first": str(era5_times[0]),
            "last": str(era5_times[-1]),
            "hours": sorted({timestamp.hour for timestamp in era5_times}),
            "metadata": str(paths.metadata(target)),
            "normalized_metadata": str(paths.metadata(target, True)),
            "normalization": str(paths.normalization(target)),
            "lowres_shape": list(low_shape),
            "highres_shape": list(high_shape),
        }

    output = paths.reports_dir / "pipeline_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print("PIPELINE VALIDATION PASSED")
    print("=" * 72)
    print("Low-res :", low_shape)
    print("High-res:", high_shape)
    print("Ratio   :", ratio)
    print("UNET    : compatible")
    print("GAN     : compatible")
    print("LDM     : compatible")
    print("Saved   :", output)
    print("=" * 72)
    return output
