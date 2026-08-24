from __future__ import annotations

import json
from pathlib import Path

from src_v2.common.config import metadata_path


def count_files(path: Path) -> int:
    """Count files recursively inside a directory."""
    return sum(
        1
        for item in path.rglob("*")
        if item.is_file()
    )


def file_size_mb(path: Path) -> float:
    """Return file size in megabytes."""
    return path.stat().st_size / (1024**2)


def run_inventory(cfg: dict) -> None:
    """
    Check that all required raw inputs exist and save a JSON inventory.

    ERA5 now uses two explicit GRIB file paths instead of the old
    cfg["paths"]["era5_raw"] directory.
    """

    checks = {
        "diffscaler_ref": Path(
            cfg["paths"]["diffscaler_ref"]
        ),
        "era5_single_levels_file": Path(
            cfg["paths"]["era5_single_levels_file"]
        ),
        "era5_850hpa_file": Path(
            cfg["paths"]["era5_850hpa_file"]
        ),
        "arome_raw": Path(
            cfg["paths"]["arome_raw"]
        ),
        "copernicus_dem": Path(
            cfg["paths"]["copernicus_dem"]
        ),
        "copernicus_landcover": Path(
            cfg["paths"]["copernicus_landcover"]
        ),
    }

    report = {}

    print("\n========== Raw Input Inventory ==========")

    for name, path in checks.items():
        exists = path.exists()
        is_file = path.is_file()
        is_dir = path.is_dir()

        entry = {
            "path": str(path),
            "exists": exists,
            "is_file": is_file,
            "is_dir": is_dir,
        }

        if is_file:
            entry["size_bytes"] = path.stat().st_size
            entry["size_mb"] = round(
                file_size_mb(path),
                3,
            )

        elif is_dir:
            entry["n_files"] = count_files(path)

        report[name] = entry

        print(f"\n{name}")
        print("-" * len(name))
        print("Path   :", path)
        print("Exists :", exists)

        if is_file:
            print("Type   : file")
            print(
                "Size   :",
                f"{entry['size_mb']:.3f} MB",
            )

        elif is_dir:
            print("Type   : directory")
            print("Files  :", entry["n_files"])

        else:
            print("Type   : missing or unsupported")

    out_file = metadata_path(
        cfg,
        "raw_inventory.json",
    )

    out_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with out_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print("\nSaved inventory:", out_file)

    missing = [
        name
        for name, entry in report.items()
        if not entry["exists"]
    ]

    if missing:
        missing_details = "\n".join(
            f"  - {name}: {report[name]['path']}"
            for name in missing
        )

        raise FileNotFoundError(
            "Missing required raw inputs:\n"
            f"{missing_details}"
        )

    wrong_types = []

    expected_files = {
        "era5_single_levels_file",
        "era5_850hpa_file",
    }

    for name, entry in report.items():
        if name in expected_files:
            if not entry["is_file"]:
                wrong_types.append(
                    f"{name} should be a file: "
                    f"{entry['path']}"
                )

    if wrong_types:
        raise ValueError(
            "Invalid ERA5 input path types:\n"
            + "\n".join(
                f"  - {message}"
                for message in wrong_types
            )
        )

    print("\nInventory validation completed successfully.")

    for name, entry in report.items():
        print(
            f"{name} OK: {entry['path']}"
        )