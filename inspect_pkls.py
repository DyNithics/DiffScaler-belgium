#!/usr/bin/env python3
"""
Inspect DiffScaler pickle files without printing complete arrays.

The script:

- Finds every .pkl and .pickle file in a directory.
- Loads pandas pickle files and ordinary Python pickle files.
- Reports object type, DataFrame shape, columns and dtypes.
- Handles columns containing unhashable NumPy arrays or lists.
- Shows compact descriptions instead of printing complete spectra or fields.
- Reports nested array shapes, lengths and basic statistics.
- Optionally inspects one specific file.
- Writes normal terminal output that can be redirected with tee.

Example
-------
python inspect_diffscaler_pkls.py \
    /home/nshettigar/projects/DiffScaler-main/pretrained_models/outputs \
    --max-rows 3 \
    | tee pretrained_models/outputs/pkl_structure_report.txt

Inspect only one file
---------------------
python inspect_diffscaler_pkls.py \
    /home/nshettigar/projects/DiffScaler-main/pretrained_models/outputs \
    --file power_spectra_trained_models.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# General formatting helpers
# ============================================================

def format_bytes(size: int) -> str:
    """Convert a byte count to a human-readable string."""

    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)

    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"

        value /= 1024.0

    return f"{size} B"


def shorten_text(value: Any, max_length: int = 200) -> str:
    """Return a shortened repr without printing very large objects."""

    try:
        text = repr(value)
    except Exception:
        text = f"<unrepresentable {type(value).__name__}>"

    if len(text) > max_length:
        return text[: max_length - 3] + "..."

    return text


def full_type_name(value: Any) -> str:
    """Return module-qualified type name."""

    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__name__}"


# ============================================================
# NumPy inspection
# ============================================================

def safe_numeric_array_statistics(array: np.ndarray) -> dict[str, Any]:
    """
    Calculate compact statistics for a NumPy array.

    The full array is never printed.
    """

    result: dict[str, Any] = {
        "shape": tuple(array.shape),
        "dtype": str(array.dtype),
        "size": int(array.size),
        "ndim": int(array.ndim),
    }

    if array.size == 0:
        return result

    if not np.issubdtype(array.dtype, np.number):
        return result

    try:
        array_float = np.asarray(array, dtype=np.float64)
        finite_mask = np.isfinite(array_float)
        finite_values = array_float[finite_mask]

        result["finite_count"] = int(finite_values.size)
        result["non_finite_count"] = int(array_float.size - finite_values.size)

        if finite_values.size > 0:
            result.update(
                {
                    "min": float(np.min(finite_values)),
                    "max": float(np.max(finite_values)),
                    "mean": float(np.mean(finite_values)),
                    "std": float(np.std(finite_values)),
                }
            )

    except (TypeError, ValueError, OverflowError):
        result["statistics"] = "not available"

    return result


def sequence_shape_summary(
    value: list[Any] | tuple[Any, ...],
    max_items: int = 10,
) -> dict[str, Any]:
    """
    Summarize a list or tuple, including nested arrays.

    Useful for columns such as `spectra`, where one DataFrame cell may contain
    a list of spectral arrays, one array per time step.
    """

    result: dict[str, Any] = {
        "type": type(value).__name__,
        "length": len(value),
    }

    if len(value) == 0:
        return result

    sampled_items = value[:max_items]
    sampled_types = Counter(full_type_name(item) for item in sampled_items)

    result["sampled_item_types"] = dict(sampled_types)

    first_item = value[0]
    result["first_item_type"] = full_type_name(first_item)

    if isinstance(first_item, np.ndarray):
        result["first_item_array"] = safe_numeric_array_statistics(first_item)

        shapes = [
            tuple(item.shape)
            for item in sampled_items
            if isinstance(item, np.ndarray)
        ]

        if shapes:
            result["sampled_array_shapes"] = sorted(set(shapes))

    elif isinstance(first_item, (list, tuple)):
        result["first_item_summary"] = sequence_shape_summary(
            first_item,
            max_items=max_items,
        )

    elif np.isscalar(first_item):
        numeric_items = []

        for item in value:
            if isinstance(item, (int, float, np.integer, np.floating)):
                numeric_items.append(item)

        if numeric_items:
            numeric_array = np.asarray(numeric_items)

            result["numeric_sequence"] = safe_numeric_array_statistics(
                numeric_array
            )

            result["first_values"] = [
                float(item)
                for item in numeric_array[: min(5, len(numeric_array))]
            ]

    return result


# ============================================================
# General object summarization
# ============================================================

def summarize_value(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 4,
    max_items: int = 5,
) -> dict[str, Any]:
    """
    Recursively summarize a Python object without printing full arrays.
    """

    if depth >= max_depth:
        return {
            "type": full_type_name(value),
            "summary": "maximum inspection depth reached",
        }

    if isinstance(value, pd.DataFrame):
        return {
            "type": "pandas.DataFrame",
            "shape": tuple(value.shape),
            "columns": list(value.columns),
            "dtypes": {
                str(column): str(dtype)
                for column, dtype in value.dtypes.items()
            },
        }

    if isinstance(value, pd.Series):
        return {
            "type": "pandas.Series",
            "name": value.name,
            "length": len(value),
            "dtype": str(value.dtype),
            "index_type": type(value.index).__name__,
        }

    if isinstance(value, pd.Index):
        return {
            "type": full_type_name(value),
            "length": len(value),
            "dtype": str(value.dtype),
            "name": value.name,
        }

    if isinstance(value, np.ndarray):
        return {
            "type": "numpy.ndarray",
            **safe_numeric_array_statistics(value),
        }

    if isinstance(value, np.generic):
        return {
            "type": full_type_name(value),
            "value": shorten_text(value.item()),
        }

    # Avoid requiring xarray to be imported.
    module_name = type(value).__module__

    if module_name.startswith("xarray"):
        summary: dict[str, Any] = {
            "type": full_type_name(value),
        }

        if hasattr(value, "sizes"):
            try:
                summary["sizes"] = dict(value.sizes)
            except Exception:
                summary["sizes"] = shorten_text(value.sizes)

        if hasattr(value, "dims"):
            summary["dims"] = shorten_text(value.dims)

        if hasattr(value, "shape"):
            summary["shape"] = tuple(value.shape)

        if hasattr(value, "dtype"):
            summary["dtype"] = str(value.dtype)

        if hasattr(value, "name"):
            summary["name"] = value.name

        if hasattr(value, "coords"):
            try:
                summary["coordinates"] = list(value.coords)
            except Exception:
                summary["coordinates"] = "not available"

        return summary

    # Avoid requiring torch to be imported.
    if module_name.startswith("torch") and hasattr(value, "shape"):
        summary = {
            "type": full_type_name(value),
            "shape": tuple(value.shape),
            "dtype": str(getattr(value, "dtype", "unknown")),
            "device": str(getattr(value, "device", "unknown")),
        }

        try:
            detached = value.detach().cpu().numpy()
            summary["statistics"] = safe_numeric_array_statistics(detached)
        except Exception:
            summary["statistics"] = "not available"

        return summary

    if isinstance(value, dict):
        keys = list(value.keys())

        return {
            "type": "dict",
            "length": len(value),
            "keys_preview": [
                shorten_text(key, max_length=100)
                for key in keys[:max_items]
            ],
            "values_preview": {
                shorten_text(key, max_length=100): summarize_value(
                    value[key],
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                )
                for key in keys[:max_items]
            },
        }

    if isinstance(value, (list, tuple)):
        basic_summary = sequence_shape_summary(
            value,
            max_items=max_items,
        )

        basic_summary["items_preview"] = [
            summarize_value(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
            )
            for item in value[:max_items]
        ]

        return basic_summary

    if isinstance(value, set):
        sampled_items = list(value)[:max_items]

        return {
            "type": "set",
            "length": len(value),
            "items_preview": [
                summarize_value(
                    item,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                )
                for item in sampled_items
            ],
        }

    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
            complex,
            type(None),
            pd.Timestamp,
            pd.Timedelta,
        ),
    ):
        return {
            "type": full_type_name(value),
            "value": shorten_text(value),
        }

    if hasattr(value, "shape"):
        try:
            shape = tuple(value.shape)
        except Exception:
            shape = shorten_text(value.shape)

        return {
            "type": full_type_name(value),
            "shape": shape,
            "repr": shorten_text(value),
        }

    return {
        "type": full_type_name(value),
        "repr": shorten_text(value),
    }


# ============================================================
# Safe uniqueness inspection
# ============================================================

def is_hashable(value: Any) -> bool:
    """Return True when a value can be hashed."""

    try:
        hash(value)
        return True
    except (TypeError, ValueError):
        return False


def safe_unique_count(series: pd.Series) -> int | str:
    """
    Calculate unique count only when values are hashable.

    NumPy arrays, lists and dictionaries are unhashable and therefore cannot
    be passed directly to pandas Series.nunique().
    """

    non_null = series.dropna()

    if len(non_null) == 0:
        return 0

    sample_size = min(25, len(non_null))
    sample = non_null.iloc[:sample_size]

    if not all(is_hashable(value) for value in sample):
        return "not calculated: values are unhashable"

    try:
        return int(series.nunique(dropna=False))
    except (TypeError, ValueError):
        return "not calculated: values are unhashable"


def safe_unique_preview(
    series: pd.Series,
    max_values: int = 20,
) -> list[Any] | str:
    """Return unique scalar values without failing on array columns."""

    non_null = series.dropna()

    if len(non_null) == 0:
        return []

    sample_size = min(25, len(non_null))
    sample = non_null.iloc[:sample_size]

    if not all(is_hashable(value) for value in sample):
        return "not available for array/list/dictionary values"

    try:
        unique_values = series.drop_duplicates().tolist()

        return [
            shorten_text(value, max_length=100)
            for value in unique_values[:max_values]
        ]

    except (TypeError, ValueError):
        return "not available for array/list/dictionary values"


# ============================================================
# Compact DataFrame preview
# ============================================================

def compact_cell(value: Any) -> str:
    """Create a one-line compact description for a DataFrame cell."""

    if isinstance(value, np.ndarray):
        return (
            f"ndarray(shape={tuple(value.shape)}, "
            f"dtype={value.dtype})"
        )

    if isinstance(value, list):
        if len(value) == 0:
            return "list(length=0)"

        first_item = value[0]

        if isinstance(first_item, np.ndarray):
            return (
                f"list(length={len(value)}, "
                f"item=ndarray(shape={tuple(first_item.shape)}, "
                f"dtype={first_item.dtype}))"
            )

        if isinstance(first_item, (list, tuple)):
            return (
                f"list(length={len(value)}, "
                f"first_item={type(first_item).__name__}"
                f"(length={len(first_item)}))"
            )

        return (
            f"list(length={len(value)}, "
            f"item_type={type(first_item).__name__})"
        )

    if isinstance(value, tuple):
        if len(value) == 0:
            return "tuple(length=0)"

        return (
            f"tuple(length={len(value)}, "
            f"item_type={type(value[0]).__name__})"
        )

    if isinstance(value, dict):
        keys = list(value.keys())

        return (
            f"dict(length={len(value)}, "
            f"keys={keys[:5]})"
        )

    module_name = type(value).__module__

    if module_name.startswith("xarray"):
        shape = getattr(value, "shape", None)
        dims = getattr(value, "dims", None)

        return (
            f"{type(value).__name__}"
            f"(shape={shape}, dims={dims})"
        )

    if module_name.startswith("torch") and hasattr(value, "shape"):
        return (
            f"{type(value).__name__}"
            f"(shape={tuple(value.shape)}, "
            f"dtype={getattr(value, 'dtype', 'unknown')})"
        )

    return shorten_text(value, max_length=120)


def print_compact_dataframe_preview(
    dataframe: pd.DataFrame,
    max_rows: int,
) -> None:
    """Print DataFrame rows without expanding object arrays."""

    preview = dataframe.head(max_rows).copy()

    for column in preview.columns:
        if preview[column].dtype == object:
            preview[column] = preview[column].map(compact_cell)

    print(preview.to_string(index=True))


# ============================================================
# Column-level inspection
# ============================================================

def inspect_sequence_column(
    series: pd.Series,
    *,
    sample_rows: int = 10,
) -> None:
    """Inspect a DataFrame column containing lists or tuples."""

    non_null = series.dropna()

    if len(non_null) == 0:
        return

    sampled_values = non_null.iloc[:sample_rows]
    sequence_lengths = []

    for value in sampled_values:
        if isinstance(value, (list, tuple)):
            sequence_lengths.append(len(value))

    if sequence_lengths:
        print(
            "  sampled sequence lengths : "
            f"{sorted(set(sequence_lengths))}"
        )

    first_value = non_null.iloc[0]

    if not isinstance(first_value, (list, tuple)):
        return

    if len(first_value) == 0:
        return

    first_item = first_value[0]

    print(f"  first item type         : {full_type_name(first_item)}")

    if isinstance(first_item, np.ndarray):
        print(
            "  first item array        : "
            f"{safe_numeric_array_statistics(first_item)}"
        )

        array_shapes = []

        for sequence in sampled_values:
            if not isinstance(sequence, (list, tuple)):
                continue

            for item in sequence[:5]:
                if isinstance(item, np.ndarray):
                    array_shapes.append(tuple(item.shape))

        if array_shapes:
            print(
                "  sampled array shapes    : "
                f"{sorted(set(array_shapes))}"
            )

    elif isinstance(
        first_item,
        (int, float, np.integer, np.floating),
    ):
        try:
            first_array = np.asarray(first_value, dtype=np.float64)

            print(
                "  numeric sequence        : "
                f"{safe_numeric_array_statistics(first_array)}"
            )

            print(
                "  first five values       : "
                f"{first_array[:5].tolist()}"
            )

        except (TypeError, ValueError):
            pass


def inspect_array_column(
    series: pd.Series,
    *,
    sample_rows: int = 10,
) -> None:
    """Inspect a DataFrame column containing NumPy arrays."""

    non_null = series.dropna()

    if len(non_null) == 0:
        return

    sampled_values = non_null.iloc[:sample_rows]

    array_shapes = [
        tuple(value.shape)
        for value in sampled_values
        if isinstance(value, np.ndarray)
    ]

    array_dtypes = [
        str(value.dtype)
        for value in sampled_values
        if isinstance(value, np.ndarray)
    ]

    if array_shapes:
        print(f"  sampled array shapes    : {sorted(set(array_shapes))}")

    if array_dtypes:
        print(f"  sampled array dtypes    : {sorted(set(array_dtypes))}")

    first_value = non_null.iloc[0]

    if isinstance(first_value, np.ndarray):
        print(
            "  first array statistics  : "
            f"{safe_numeric_array_statistics(first_value)}"
        )

        flattened = first_value.ravel()

        if flattened.size > 0:
            print(
                "  first array values      : "
                f"{flattened[:5].tolist()}"
            )


def print_dataframe_details(
    dataframe: pd.DataFrame,
    *,
    max_rows: int,
) -> None:
    """Print a robust and compact DataFrame inspection report."""

    print("\nDataFrame information")
    print("-" * 100)
    print(f"Shape   : {dataframe.shape}")
    print(f"Index   : {type(dataframe.index).__name__}")
    print(f"Columns : {list(dataframe.columns)}")

    print("\nColumn dtypes")
    print(dataframe.dtypes.to_string())

    print("\nNon-null values")
    print(dataframe.notna().sum().to_string())

    print("\nMemory use by column")

    try:
        memory = dataframe.memory_usage(index=True, deep=True)

        formatted_memory = memory.map(
            lambda value: format_bytes(int(value))
        )

        print(formatted_memory.to_string())
        print(
            "Total estimated DataFrame memory: "
            f"{format_bytes(int(memory.sum()))}"
        )

    except Exception as error:
        print(f"Memory calculation failed: {error}")

    print(f"\nFirst {max_rows} rows — compact preview")
    print("-" * 100)
    print_compact_dataframe_preview(
        dataframe,
        max_rows=max_rows,
    )

    print("\nColumn-specific summaries")
    print("-" * 100)

    for column in dataframe.columns:
        series = dataframe[column]
        non_null = series.dropna()

        print(f"\n[{column}]")
        print(f"  dtype                    : {series.dtype}")
        print(f"  non-null                 : {series.notna().sum()}")
        print(f"  null                     : {series.isna().sum()}")
        print(f"  unique                   : {safe_unique_count(series)}")

        if len(non_null) == 0:
            continue

        first_value = non_null.iloc[0]

        print(f"  first value type         : {full_type_name(first_value)}")
        print(f"  first value compact      : {compact_cell(first_value)}")

        sampled_types = Counter(
            full_type_name(value)
            for value in non_null.iloc[: min(100, len(non_null))]
        )

        print(f"  sampled contained types  : {dict(sampled_types)}")

        # Print scalar unique values for categorical columns.
        if all(
            is_hashable(value)
            for value in non_null.iloc[: min(25, len(non_null))]
        ):
            unique_preview = safe_unique_preview(series)

            print(f"  unique values preview    : {unique_preview}")

        # Detailed array inspection.
        if isinstance(first_value, np.ndarray):
            inspect_array_column(series)

        # Detailed list/tuple inspection.
        elif isinstance(first_value, (list, tuple)):
            inspect_sequence_column(series)

        # Detailed xarray inspection.
        elif type(first_value).__module__.startswith("xarray"):
            print(
                "  xarray summary           : "
                f"{summarize_value(first_value)}"
            )

        # Detailed torch tensor inspection.
        elif type(first_value).__module__.startswith("torch"):
            print(
                "  tensor summary           : "
                f"{summarize_value(first_value)}"
            )

        # Numeric pandas column.
        if (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        ):
            print("  numeric statistics:")

            try:
                description = series.describe()
                formatted = "\n".join(
                    f"    {index}: {value}"
                    for index, value in description.items()
                )
                print(formatted)

            except Exception as error:
                print(f"    Statistics failed: {error}")

        # Datetime pandas column.
        if pd.api.types.is_datetime64_any_dtype(series):
            print(f"  earliest                 : {series.min()}")
            print(f"  latest                   : {series.max()}")


# ============================================================
# Top-level object inspection
# ============================================================

def load_pickle_file(path: Path) -> tuple[Any, str]:
    """
    Load a pickle using pandas first, then ordinary pickle.

    Returns
    -------
    object
        Loaded Python object.
    loader_name
        Name of the successful loader.
    """

    pandas_error: Exception | None = None

    try:
        return pd.read_pickle(path), "pandas.read_pickle"

    except Exception as error:
        pandas_error = error

    try:
        with path.open("rb") as file:
            return pickle.load(file), "pickle.load"

    except Exception as pickle_error:
        raise RuntimeError(
            "Could not load pickle file.\n"
            f"pandas.read_pickle error: {pandas_error}\n"
            f"pickle.load error: {pickle_error}"
        ) from pickle_error


def inspect_dictionary(dictionary: dict[Any, Any]) -> None:
    """Print the structure of a top-level dictionary."""

    print("\nDictionary information")
    print("-" * 100)
    print(f"Number of keys: {len(dictionary)}")

    for index, (key, value) in enumerate(dictionary.items()):
        print(f"\nKey {index}: {shorten_text(key, max_length=200)}")
        print(f"Value type: {full_type_name(value)}")
        print(f"Summary   : {summarize_value(value)}")


def inspect_sequence(sequence: list[Any] | tuple[Any, ...]) -> None:
    """Print the structure of a top-level list or tuple."""

    print("\nSequence information")
    print("-" * 100)
    print(f"Type   : {type(sequence).__name__}")
    print(f"Length : {len(sequence)}")

    if len(sequence) == 0:
        return

    sampled_types = Counter(
        full_type_name(value)
        for value in sequence[: min(100, len(sequence))]
    )

    print(f"Sampled item types: {dict(sampled_types)}")
    print(f"Summary: {summarize_value(sequence)}")


def inspect_pickle(path: Path, max_rows: int) -> None:
    """Inspect one pickle file."""

    print("\n" + "=" * 100)
    print(f"FILE: {path}")
    print("=" * 100)

    try:
        file_size = path.stat().st_size
        print(f"Disk size   : {format_bytes(file_size)}")
    except OSError:
        print("Disk size   : not available")

    try:
        obj, loader = load_pickle_file(path)

    except Exception as error:
        print(f"ERROR: {error}")
        return

    print(f"Loaded with : {loader}")
    print(f"Object type : {full_type_name(obj)}")
    print(f"Top summary : {summarize_value(obj)}")

    if isinstance(obj, pd.DataFrame):
        print_dataframe_details(
            obj,
            max_rows=max_rows,
        )

    elif isinstance(obj, pd.Series):
        print("\nSeries information")
        print("-" * 100)
        print(f"Name   : {obj.name}")
        print(f"Length : {len(obj)}")
        print(f"Dtype  : {obj.dtype}")
        print(f"Head   :\n{obj.head(max_rows).map(compact_cell).to_string()}")

    elif isinstance(obj, dict):
        inspect_dictionary(obj)

    elif isinstance(obj, (list, tuple)):
        inspect_sequence(obj)

    elif isinstance(obj, np.ndarray):
        print("\nArray information")
        print("-" * 100)
        print(safe_numeric_array_statistics(obj))

    else:
        print("\nObject representation")
        print("-" * 100)
        print(shorten_text(obj, max_length=1000))


# ============================================================
# File discovery
# ============================================================

def find_pickle_files(
    directory: Path,
    requested_file: str | None,
    recursive: bool,
) -> list[Path]:
    """Find pickle files according to command-line arguments."""

    if requested_file:
        requested_path = Path(requested_file).expanduser()

        if not requested_path.is_absolute():
            requested_path = directory / requested_path

        requested_path = requested_path.resolve()

        if not requested_path.exists():
            raise FileNotFoundError(
                f"Requested pickle file does not exist: {requested_path}"
            )

        if not requested_path.is_file():
            raise ValueError(
                f"Requested path is not a file: {requested_path}"
            )

        return [requested_path]

    if recursive:
        patterns = ["**/*.pkl", "**/*.pickle"]
    else:
        patterns = ["*.pkl", "*.pickle"]

    pickle_files: set[Path] = set()

    for pattern in patterns:
        pickle_files.update(directory.glob(pattern))

    return sorted(
        path.resolve()
        for path in pickle_files
        if path.is_file()
    )


# ============================================================
# Main
# ============================================================

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Inspect the content and structure of DiffScaler pickle files "
            "without printing complete arrays."
        )
    )

    parser.add_argument(
        "directory",
        nargs="?",
        default=(
            "/home/nshettigar/projects/"
            "DiffScaler-main/pretrained_models/outputs"
        ),
        help=(
            "Directory containing pickle files. "
            "Default: DiffScaler pretrained_models/outputs"
        ),
    )

    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help=(
            "Inspect one specific file. This may be an absolute path "
            "or a file name relative to the supplied directory."
        ),
    )

    parser.add_argument(
        "--max-rows",
        type=int,
        default=3,
        help="Number of compact DataFrame rows to display. Default: 3",
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search subdirectories recursively.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the pickle inspection."""

    args = parse_arguments()

    directory = Path(args.directory).expanduser().resolve()

    if not directory.exists():
        print(
            f"ERROR: Directory does not exist: {directory}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not directory.is_dir():
        print(
            f"ERROR: Path is not a directory: {directory}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if args.max_rows < 1:
        print(
            "ERROR: --max-rows must be at least 1.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    try:
        pickle_files = find_pickle_files(
            directory=directory,
            requested_file=args.file,
            recursive=args.recursive,
        )

    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    if not pickle_files:
        print(f"No pickle files found in: {directory}")
        raise SystemExit(0)

    print("=" * 100)
    print("DIFFSCALER PICKLE INSPECTION")
    print("=" * 100)
    print(f"Directory          : {directory}")
    print(f"Files found        : {len(pickle_files)}")
    print(f"Compact rows shown : {args.max_rows}")
    print(f"Recursive search   : {args.recursive}")

    print("\nFiles to inspect")

    for index, path in enumerate(pickle_files, start=1):
        print(
            f"  {index:02d}. {path.name} "
            f"({format_bytes(path.stat().st_size)})"
        )

    for path in pickle_files:
        inspect_pickle(
            path=path,
            max_rows=args.max_rows,
        )

    print("\n" + "=" * 100)
    print("INSPECTION COMPLETED")
    print("=" * 100)


if __name__ == "__main__":
    main()