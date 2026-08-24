import numpy as np


def fail(message):
    raise ValueError(f"VALIDATION FAILED: {message}")


def validate_equal(name, actual, expected):
    if actual != expected:
        fail(f"{name}: expected {expected}, got {actual}")


def validate_crs(actual, expected):
    if str(actual) != str(expected):
        fail(f"CRS mismatch: expected {expected}, got {actual}")


def validate_shape(actual_height, actual_width, expected_height, expected_width):
    if (actual_height, actual_width) != (expected_height, expected_width):
        fail(
            f"Shape mismatch: expected {(expected_height, expected_width)}, "
            f"got {(actual_height, actual_width)}"
        )


def validate_resolution(actual_res, expected_res):
    ax, ay = actual_res
    if not np.isclose(abs(ax), expected_res) or not np.isclose(abs(ay), expected_res):
        fail(f"Resolution mismatch: expected {expected_res}, got {actual_res}")


def validate_band_count(actual, expected):
    if actual != expected:
        fail(f"Band count mismatch: expected {expected}, got {actual}")


def validate_no_nan(array, name):
    if np.isnan(array).any():
        fail(f"{name} contains NaN values")


def validate_finite(array, name):
    if not np.isfinite(array).all():
        fail(f"{name} contains NaN or infinite values")