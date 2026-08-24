from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_utils import load_pt_zst, save_pt_zst, validate_sample_list
from src.normalize_data import LOWRES_VARS, TARGET_VARIABLES, normalize_samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize processed Belgian verification data with DSM training statistics."
    )
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--dsm-normalization", type=Path, required=True)
    parser.add_argument("--export-root", type=Path, required=True)
    args = parser.parse_args()

    work_root = args.work_root.expanduser().resolve()
    export_root = args.export_root.expanduser().resolve()
    dsm_file = args.dsm_normalization.expanduser().resolve()
    with dsm_file.open("rb") as handle:
        dsm = pickle.load(handle)

    low_stats = dsm["ERA5"]
    high_stats = dsm["CMCC"]
    missing_low = set(LOWRES_VARS) - (
        set(low_stats["mean"]) & set(low_stats["std"])
    )
    missing_high = set().union(*map(set, TARGET_VARIABLES.values())) - (
        set(high_stats["mean"]) & set(high_stats["std"])
    )
    if missing_low or missing_high:
        raise KeyError(
            f"DSM statistics are incomplete; lowres={sorted(missing_low)}, "
            f"highres={sorted(missing_high)}"
        )

    low_file = work_root / "data/processed/lowres/ERA5_lowres.pt.zst"
    low = validate_sample_list(load_pt_zst(low_file), "ERA5", LOWRES_VARS)
    normalized_low = None

    export_low_dir = export_root / "processed_normalized_dsm/lowres"
    export_high_dir = export_root / "processed_normalized_dsm/highres"
    export_metadata_dir = export_root / "metadata"
    for directory in (export_low_dir, export_high_dir, export_metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for target, high_vars in TARGET_VARIABLES.items():
        normalization = {
            "lowres": {
                variable: {
                    "mean": float(low_stats["mean"][variable]),
                    "std": float(low_stats["std"][variable]),
                }
                for variable in LOWRES_VARS
            },
            "highres": {
                variable: {
                    "mean": float(high_stats["mean"][variable]),
                    "std": float(high_stats["std"][variable]),
                }
                for variable in high_vars
            },
            "n_timesteps": len(low),
            "highres_source": "cerra",
            "selected_highres_kind": target,
            "selected_highres_vars": high_vars,
            "lowres_vars": LOWRES_VARS,
            "statistics_source": str(dsm_file),
            "lowres_file": str(low_file),
            "highres_file": str(
                work_root / f"data/processed/highres/CERRA_highres_{target}.pt.zst"
            ),
        }

        if normalized_low is None:
            normalized_low = normalize_samples(
                low, normalization, "lowres", LOWRES_VARS
            )
            save_pt_zst(
                normalized_low,
                export_low_dir / "ERA5_lowres_norm_verif.pt.zst",
            )

        high_file = work_root / f"data/processed/highres/CERRA_highres_{target}.pt.zst"
        high = validate_sample_list(load_pt_zst(high_file), f"CERRA {target}", high_vars)
        normalized_high = normalize_samples(
            high, normalization, "highres", high_vars
        )
        for sample in normalized_high:
            for variable in high_vars:
                if not np.isfinite(np.asarray(sample[variable])).all():
                    raise ValueError(f"Non-finite DSM-normalized values in {target}/{variable}.")
        save_pt_zst(
            normalized_high,
            export_high_dir / f"CERRA_highres_{target}_norm_verif.pt.zst",
        )

        normalization_export = export_root / f"normalization_{target}_dsm_verif.pkl"
        with normalization_export.open("wb") as handle:
            pickle.dump(normalization, handle)

        metadata = pd.read_csv(
            work_root / f"data/metadata/metadata_{target}.csv"
        )
        metadata["files_path_low"] = (
            "./processed_normalized_dsm/lowres/ERA5_lowres_norm_verif.pt.zst"
        )
        metadata["files_path_high"] = (
            "./processed_normalized_dsm/highres/"
            f"CERRA_highres_{target}_norm_verif.pt.zst"
        )
        metadata.to_csv(
            export_metadata_dir / f"metadata_{target}_dsm_normalized_verif.csv",
            index=False,
        )

    print(f"DSM-normalized verification data exported to {export_root}")


if __name__ == "__main__":
    main()
