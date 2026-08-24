from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .paths import PipelinePaths


def export_to_diffscaler(
    cfg: dict,
    paths: PipelinePaths,
) -> Path:
    """
    Copy the final verification products into the main DiffScaler
    Belgium data directory.

    Copied files receive the suffix "_verif".

    The normalized metadata CSVs are rewritten so that
    files_path_low and files_path_high point to the renamed
    verification PT.ZST files.
    """

    if "diffscaler_export_root" not in cfg:
        raise KeyError(
            "config.yaml must contain 'diffscaler_export_root'."
        )

    destination_root = Path(
        cfg["diffscaler_export_root"]
    ).expanduser().resolve()

    metadata_dir = destination_root / "metadata"
    normalized_lowres_dir = (
        destination_root
        / "processed_normalized"
        / "lowres"
    )
    normalized_highres_dir = (
        destination_root
        / "processed_normalized"
        / "highres"
    )
    static_dir = destination_root / "static_var"

    metadata_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalized_lowres_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalized_highres_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    static_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 78)
    print("Exporting verification data to DiffScaler Belgium")
    print("=" * 78)
    print("Destination:", destination_root)

    # ============================================================
    # Grid definition
    # ============================================================

    if not paths.grid_file.is_file():
        raise FileNotFoundError(
            f"Grid definition not found: {paths.grid_file}"
        )
    destination_grid = destination_root / "grid_definition.json"
    shutil.copy2(paths.grid_file, destination_grid)
    print()
    print("Copied grid definition:")
    print(" ", paths.grid_file)
    print("    ->")
    print(" ", destination_grid)

    # ============================================================
    # 0. Static model inputs
    # ============================================================

    static_sources = (
        paths.dem_file,
        paths.latitude_file,
        paths.landcover_onehot_file,
    )
    for source_static in static_sources:
        if not source_static.is_file():
            raise FileNotFoundError(
                f"Processed static file not found: {source_static}"
            )
        destination_static = static_dir / source_static.name
        shutil.copy2(source_static, destination_static)
        print()
        print("Copied static data:")
        print(" ", source_static)
        print("    ->")
        print(" ", destination_static)

    # ============================================================
    # 1. Shared normalized ERA5
    # ============================================================

    source_lowres = paths.normalized_lowres

    if not source_lowres.is_file():
        raise FileNotFoundError(
            f"Normalized ERA5 file not found: {source_lowres}"
        )

    destination_lowres = (
        normalized_lowres_dir
        / "ERA5_lowres_norm_verif.pt.zst"
    )

    shutil.copy2(
        source_lowres,
        destination_lowres,
    )

    print()
    print("Copied ERA5:")
    print(" ", source_lowres)
    print("    ->")
    print(" ", destination_lowres)

    # ============================================================
    # 2. Target-specific files
    # ============================================================

    for target in cfg["highres"]["targets"]:

        # --------------------------------------------------------
        # CERRA normalized high-resolution data
        # --------------------------------------------------------

        source_highres = paths.normalized_highres(
            target
        )

        if not source_highres.is_file():
            raise FileNotFoundError(
                f"Normalized CERRA {target} file not found: "
                f"{source_highres}"
            )

        destination_highres = (
            normalized_highres_dir
            / f"CERRA_highres_{target}_norm_verif.pt.zst"
        )

        shutil.copy2(
            source_highres,
            destination_highres,
        )

        print()
        print(f"Copied CERRA {target}:")
        print(" ", source_highres)
        print("    ->")
        print(" ", destination_highres)

        # --------------------------------------------------------
        # Normalization PKL
        # --------------------------------------------------------

        source_normalization = paths.normalization(
            target
        )

        if not source_normalization.is_file():
            raise FileNotFoundError(
                f"Normalization file not found: "
                f"{source_normalization}"
            )

        destination_normalization = (
            destination_root
            / f"normalization_{target}_verif.pkl"
        )

        shutil.copy2(
            source_normalization,
            destination_normalization,
        )

        print()
        print(f"Copied normalization {target}:")
        print(" ", source_normalization)
        print("    ->")
        print(" ", destination_normalization)

        # --------------------------------------------------------
        # Normalized metadata
        #
        # Do NOT simply copy it because the PT.ZST filenames
        # have changed. Rewrite the file references.
        # --------------------------------------------------------

        source_metadata = paths.metadata(
            target,
            normalized=True,
        )

        if not source_metadata.is_file():
            raise FileNotFoundError(
                f"Normalized metadata not found: "
                f"{source_metadata}"
            )

        dataframe = pd.read_csv(
            source_metadata
        )

        required_columns = {
            "ref_time",
            "files_path_low",
            "files_path_high",
            "hour",
        }

        missing_columns = (
            required_columns
            - set(dataframe.columns)
        )

        if missing_columns:
            raise KeyError(
                f"{source_metadata.name} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        # Paths are relative to data/belgium.
        dataframe["files_path_low"] = (
            "./processed_normalized/lowres/"
            "ERA5_lowres_norm_verif.pt.zst"
        )

        dataframe["files_path_high"] = (
            "./processed_normalized/highres/"
            f"CERRA_highres_{target}_norm_verif.pt.zst"
        )

        destination_metadata = (
            metadata_dir
            / f"metadata_{target}_normalized_verif.csv"
        )

        dataframe.to_csv(
            destination_metadata,
            index=False,
        )

        print()
        print(f"Created metadata {target}:")
        print(" ", destination_metadata)

    # ============================================================
    # Summary
    # ============================================================

    print()
    print("=" * 78)
    print("Verification export completed")
    print("=" * 78)

    print()
    print("Shared ERA5:")
    print(
        destination_root
        / "processed_normalized"
        / "lowres"
        / "ERA5_lowres_norm_verif.pt.zst"
    )

    print()
    print("Grid definition:")
    print(destination_grid)

    print()
    print("Static data:")
    for source_static in static_sources:
        print(static_dir / source_static.name)

    for target in cfg["highres"]["targets"]:
        print()
        print(f"{target}:")
        print(
            destination_root
            / "processed_normalized"
            / "highres"
            / f"CERRA_highres_{target}_norm_verif.pt.zst"
        )
        print(
            destination_root
            / "metadata"
            / f"metadata_{target}_normalized_verif.csv"
        )
        print(
            destination_root
            / f"normalization_{target}_verif.pkl"
        )

    return destination_root
