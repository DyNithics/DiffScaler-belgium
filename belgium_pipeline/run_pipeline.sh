#!/usr/bin/env bash

# ============================================================
# DiffScaler Belgium pipeline runner
#
# Supports:
#   - CERRA high-resolution data
#   - AROME high-resolution data
#
# Main fixes:
#   - Does not call the nonexistent validate_cerra stage
#   - Uses source-dependent normalization/output filenames
#   - Displays the correct CERRA time step (3 hours)
#   - Checks all exported DiffScaler files at the end
#   - Allows each major stage group to be enabled/disabled
#
# Examples:
#   ./run_pipeline.sh
#   HIGHRES_SOURCE=CERRA ./run_pipeline.sh
#   DOWNLOAD_ERA5=0 DOWNLOAD_CERRA=0 ./run_pipeline.sh
#   CLEAN_OUTPUTS=0 ./run_pipeline.sh
# ============================================================

set -Eeuo pipefail


# ============================================================
# 1. User settings
# ============================================================

# Directory containing this script, run_pipeline_v2.py, and the YAML config.
PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Configuration file. May be overridden from the command line, for example:
# CONFIG_FILE=config_belgium_cerra.yaml ./run_pipeline.sh
CONFIG_FILE="${CONFIG_FILE:-config_belgium.yaml}"
CONFIG_PATH="${PIPELINE_DIR}/${CONFIG_FILE}"

# Belgium data directory used internally by the pipeline.
PIPELINE_DATA_ROOT="${PIPELINE_DATA_ROOT:-${PIPELINE_DIR}/data}"

# Final directory read by DiffScaler notebooks/training/inference.
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${PIPELINE_DIR}/.." && pwd)}"
MODEL_DATA_ROOT="${MODEL_DATA_ROOT:-${PROJECT_ROOT}/data/belgium}"

# Select CERRA or AROME. The value is normalized to uppercase below.
HIGHRES_SOURCE="${HIGHRES_SOURCE:-CERRA}"
HIGHRES_SOURCE="${HIGHRES_SOURCE^^}"

# High-resolution target expected by the current run.
# Supported values in the current Belgium pipeline are normally 2mT or WS10.
TARGET_VAR="${TARGET_VAR:-2mT}"

# Python executable. Uses the currently activated environment by default.
PYTHON_BIN="${PYTHON_BIN:-python}"
PIPELINE_SCRIPT="${PIPELINE_SCRIPT:-${PIPELINE_DIR}/run_pipeline_v2.py}"

# Stage switches: 1 = run, 0 = skip.
CLEAN_OUTPUTS="${CLEAN_OUTPUTS:-0}"
RUN_STATIC_STAGES="${RUN_STATIC_STAGES:-0}"
DOWNLOAD_ERA5="${DOWNLOAD_ERA5:-0}"
DOWNLOAD_CERRA="${DOWNLOAD_CERRA:-0}"
PROCESS_ERA5="${PROCESS_ERA5:-1}"
PROCESS_HIGHRES="${PROCESS_HIGHRES:-1}"
RUN_VALIDATE_HIGHRES="${RUN_VALIDATE_HIGHRES:-1}"
RUN_METADATA="${RUN_METADATA:-1}"
RUN_NORMALIZATION="${RUN_NORMALIZATION:-1}"
RUN_NORMALIZE_INPUTS="${RUN_NORMALIZE_INPUTS:-1}"


# ============================================================
# 2. Formatting and error handling
# ============================================================

print_section() {
    echo
    echo "============================================================"
    echo "$1"
    echo "============================================================"
}

fatal() {
    echo "ERROR: $*" >&2
    exit 1
}

on_error() {
    local exit_code=$?
    local line_number=${1:-unknown}
    echo >&2
    echo "Pipeline failed at line ${line_number} with exit code ${exit_code}." >&2
    exit "${exit_code}"
}

trap 'on_error ${LINENO}' ERR

run_stage() {
    local stage="$1"
    print_section "Running stage: ${stage}"
    (
        cd "${PIPELINE_DIR}"
        "${PYTHON_BIN}" "${PIPELINE_SCRIPT}" \
            --config "${CONFIG_FILE}" \
            --stage "${stage}"
    )
}

require_file() {
    local file_path="$1"
    local description="$2"

    if [[ ! -f "${file_path}" ]]; then
        fatal "Missing ${description}: ${file_path}"
    fi

    printf '%-30s %s\n' "${description}:" "${file_path}"
}

require_directory() {
    local directory="$1"
    local description="$2"

    if [[ ! -d "${directory}" ]]; then
        fatal "Missing ${description}: ${directory}"
    fi
}


# ============================================================
# 3. Validate settings
# ============================================================

[[ -f "${CONFIG_PATH}" ]] || fatal "Configuration file not found: ${CONFIG_PATH}"
[[ -f "${PIPELINE_SCRIPT}" ]] || fatal "Pipeline script not found: ${PIPELINE_SCRIPT}"
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || fatal "Python executable not found: ${PYTHON_BIN}"

case "${HIGHRES_SOURCE}" in
    CERRA)
        HIGHRES_TIME_STEP="3 hours"
        HIGHRES_DOWNLOAD_SWITCH="${DOWNLOAD_CERRA}"
        ;;
    AROME)
        HIGHRES_TIME_STEP="1 hour"
        HIGHRES_DOWNLOAD_SWITCH="0"
        ;;
    *)
        fatal "Unsupported HIGHRES_SOURCE='${HIGHRES_SOURCE}'. Use CERRA or AROME."
        ;;
esac

case "${TARGET_VAR}" in
    2mT|WS10)
        ;;
    *)
        fatal "Unsupported TARGET_VAR='${TARGET_VAR}'. Use 2mT or WS10."
        ;;
esac


# ============================================================
# 4. Resolve expected source-dependent filenames
# ============================================================

LOWRES_RAW_NAME="era5_lowres_16km_epsg3035.pt.zst"
LOWRES_NORM_NAME="era5_lowres_16km_epsg3035_norm.pt.zst"

case "${HIGHRES_SOURCE}" in
    CERRA)
        HIGHRES_RAW_NAME="CERRA_highres_${TARGET_VAR}_EPSG3035_2km.pt.zst"
        HIGHRES_NORM_NAME="CERRA_highres_${TARGET_VAR}_EPSG3035_2km_norm.pt.zst"
        NORMALIZATION_NAME="normalization_era5_cerra_belgium.pkl"
        NORMALIZE_REPORT_NAME="normalize_inputs_summary_cerra.json"
        ;;
    AROME)
        HIGHRES_RAW_NAME="AROME_highres_${TARGET_VAR}_EPSG3035_2km.pt.zst"
        HIGHRES_NORM_NAME="AROME_highres_${TARGET_VAR}_EPSG3035_2km_norm.pt.zst"
        NORMALIZATION_NAME="normalization_era5_arome_belgium.pkl"
        NORMALIZE_REPORT_NAME="normalize_inputs_summary_arome.json"
        ;;
esac

PIPELINE_LOWRES_RAW="${PIPELINE_DATA_ROOT}/processed/lowres/${LOWRES_RAW_NAME}"
PIPELINE_HIGHRES_RAW="${PIPELINE_DATA_ROOT}/processed/highres/${HIGHRES_RAW_NAME}"
PIPELINE_LOWRES_NORM="${PIPELINE_DATA_ROOT}/processed_normalized/lowres/${LOWRES_NORM_NAME}"
PIPELINE_HIGHRES_NORM="${PIPELINE_DATA_ROOT}/processed_normalized/highres/${HIGHRES_NORM_NAME}"
PIPELINE_METADATA_RAW="${PIPELINE_DATA_ROOT}/metadata/metadata_belgium.csv"
PIPELINE_METADATA_NORM="${PIPELINE_DATA_ROOT}/metadata/metadata_belgium_normalized.csv"
PIPELINE_NORMALIZATION="${PIPELINE_DATA_ROOT}/processed/${NORMALIZATION_NAME}"

EXPORTED_LOWRES_NORM="${MODEL_DATA_ROOT}/processed_normalized/${LOWRES_NORM_NAME}"
EXPORTED_HIGHRES_NORM="${MODEL_DATA_ROOT}/processed_normalized/${HIGHRES_NORM_NAME}"
EXPORTED_METADATA_NORM="${MODEL_DATA_ROOT}/metadata/metadata_belgium_normalized.csv"
EXPORTED_NORMALIZATION="${MODEL_DATA_ROOT}/${NORMALIZATION_NAME}"


# ============================================================
# 5. Print configuration
# ============================================================

print_section "Configuration"
printf '%-23s: %s\n' "Pipeline directory" "${PIPELINE_DIR}"
printf '%-23s: %s\n' "Config file" "${CONFIG_FILE}"
printf '%-23s: %s\n' "Model data root" "${MODEL_DATA_ROOT}"
printf '%-23s: %s\n' "High-resolution source" "${HIGHRES_SOURCE}"
printf '%-23s: %s\n' "High-resolution target" "${TARGET_VAR}"
printf '%-23s: %s\n' "High-res time step" "${HIGHRES_TIME_STEP}"
printf '%-23s: %s\n' "Download ERA5" "${DOWNLOAD_ERA5}"
printf '%-23s: %s\n' "Download CERRA" "${HIGHRES_DOWNLOAD_SWITCH}"
printf '%-23s: %s\n' "Validate high-res" "${RUN_VALIDATE_HIGHRES}"
printf '%-23s: %s\n' "Clean old outputs" "${CLEAN_OUTPUTS}"


# ============================================================
# 6. Remove old time-dependent outputs
# ============================================================

if [[ "${CLEAN_OUTPUTS}" == "1" ]]; then
    print_section "Removing old time-dependent pipeline outputs"

    # Preserve static-data products. Remove only files regenerated from the
    # selected meteorological period.
    rm -f -- \
        "${PIPELINE_DATA_ROOT}/processed/lowres/"*.pt.zst \
        "${PIPELINE_DATA_ROOT}/processed/highres/"*.pt.zst \
        "${PIPELINE_DATA_ROOT}/processed/normalization_era5_"*_belgium.pkl \
        "${PIPELINE_DATA_ROOT}/processed_normalization/"*.pkl \
        "${PIPELINE_DATA_ROOT}/processed_normalized/lowres/"*.pt.zst \
        "${PIPELINE_DATA_ROOT}/processed_normalized/highres/"*.pt.zst \
        "${PIPELINE_DATA_ROOT}/metadata/metadata_belgium.csv" \
        "${PIPELINE_DATA_ROOT}/metadata/metadata_belgium_normalized.csv" \
        2>/dev/null || true

    rm -rf -- \
        "${PIPELINE_DATA_ROOT}/reports/era5" \
        2>/dev/null || true

    rm -f -- \
        "${PIPELINE_DATA_ROOT}/reports/normalization_summary_era5_"*.json \
        "${PIPELINE_DATA_ROOT}/reports/normalize_inputs_summary_"*.json \
        2>/dev/null || true

    print_section "Removing old exported DiffScaler files"

    rm -f -- \
        "${MODEL_DATA_ROOT}/processed_normalized/era5_lowres_16km_epsg3035_norm.pt.zst" \
        "${MODEL_DATA_ROOT}/processed_normalized/CERRA_highres_"*_EPSG3035_2km_norm.pt.zst \
        "${MODEL_DATA_ROOT}/processed_normalized/AROME_highres_"*_EPSG3035_2km_norm.pt.zst \
        "${MODEL_DATA_ROOT}/metadata/metadata_belgium_normalized.csv" \
        "${MODEL_DATA_ROOT}/normalization_era5_cerra_belgium.pkl" \
        "${MODEL_DATA_ROOT}/normalization_era5_arome_belgium.pkl" \
        2>/dev/null || true
fi


# ============================================================
# 7. Optional static-data stages
# ============================================================

if [[ "${RUN_STATIC_STAGES}" == "1" ]]; then
    run_stage "setup"
    run_stage "grid"
    run_stage "process_dem"
    run_stage "process_landcover"
    run_stage "process_geojson"
    run_stage "static"
    run_stage "validate_static"
fi


# ============================================================
# 8. Download meteorological data
# ============================================================

if [[ "${DOWNLOAD_ERA5}" == "1" ]]; then
    run_stage "download_era5"
fi

if [[ "${HIGHRES_SOURCE}" == "CERRA" && "${DOWNLOAD_CERRA}" == "1" ]]; then
    run_stage "download_cerra"
fi

# AROME is normally supplied externally. No download_arome stage is called.


# ============================================================
# 9. Process ERA5 and high-resolution data
# ============================================================

if [[ "${PROCESS_ERA5}" == "1" ]]; then
    run_stage "process_era5_lowres"
fi

if [[ "${PROCESS_HIGHRES}" == "1" ]]; then
    case "${HIGHRES_SOURCE}" in
        CERRA)
            run_stage "process_cerra_highres"
            ;;
        AROME)
            run_stage "process_arome_highres"
            ;;
    esac
fi


# ============================================================
# 10. Validate high-resolution processing
# ============================================================

if [[ "${RUN_VALIDATE_HIGHRES}" == "1" ]]; then
    case "${HIGHRES_SOURCE}" in
        CERRA)
            # run_pipeline_v2.py currently has no validate_cerra stage.
            # Verify the processed file directly instead of calling an
            # unregistered command-line stage.
            print_section "Checking processed CERRA output"
            require_file "${PIPELINE_HIGHRES_RAW}" "processed CERRA file"
            echo "CERRA validation stage is not currently implemented; file check passed."
            ;;
        AROME)
            run_stage "validate_arome"
            ;;
    esac
fi


# ============================================================
# 11. Metadata, statistics, and normalization
# ============================================================

if [[ "${RUN_METADATA}" == "1" ]]; then
    run_stage "create_metadata"
fi

if [[ "${RUN_NORMALIZATION}" == "1" ]]; then
    run_stage "create_normalization"
fi

if [[ "${RUN_NORMALIZE_INPUTS}" == "1" ]]; then
    run_stage "normalize_inputs"
fi


# ============================================================
# 12. Inspect generated pipeline metadata
# ============================================================

print_section "Checking generated pipeline metadata"
require_file "${PIPELINE_METADATA_NORM}" "normalized metadata"

echo
echo "First metadata rows:"
head -n 4 "${PIPELINE_METADATA_NORM}"

echo
echo "Last metadata rows:"
tail -n 3 "${PIPELINE_METADATA_NORM}"


# ============================================================
# 13. Verify files exported for DiffScaler
# ============================================================

print_section "Checking exported DiffScaler files"

require_directory "${MODEL_DATA_ROOT}" "DiffScaler model-data directory"
require_file "${EXPORTED_LOWRES_NORM}" "exported normalized ERA5 file"
require_file "${EXPORTED_HIGHRES_NORM}" "exported normalized ${HIGHRES_SOURCE} file"
require_file "${EXPORTED_METADATA_NORM}" "exported normalized metadata"
require_file "${EXPORTED_NORMALIZATION}" "exported normalization file"


# ============================================================
# 14. Optional timestamp consistency check
# ============================================================

print_section "Checking normalized metadata timestamps"

"${PYTHON_BIN}" - "${EXPORTED_METADATA_NORM}" <<'PY'
import sys
from pathlib import Path

import pandas as pd

metadata_path = Path(sys.argv[1])
df = pd.read_csv(metadata_path)

required = {"ref_time", "files_path_low", "files_path_high", "hour"}
missing = required.difference(df.columns)
if missing:
    raise SystemExit(
        "Metadata is missing required columns: " + ", ".join(sorted(missing))
    )

if df.empty:
    raise SystemExit("Normalized metadata contains no rows.")

ref_time = pd.to_datetime(df["ref_time"], errors="raise")

if ref_time.duplicated().any():
    duplicated = ref_time[ref_time.duplicated()].astype(str).tolist()
    raise SystemExit(f"Duplicate metadata timestamps found: {duplicated[:5]}")

if not ref_time.is_monotonic_increasing:
    raise SystemExit("Metadata timestamps are not sorted in ascending order.")

print(f"Rows             : {len(df)}")
print(f"First timestamp  : {ref_time.iloc[0]}")
print(f"Last timestamp   : {ref_time.iloc[-1]}")
print(f"Timestamp hours  : {ref_time.dt.hour.tolist()}")
print(f"Metadata indices : {df['hour'].tolist()}")

# The existing DiffScaler metadata convention can use `hour` as a sequential
# sample index. Therefore, do not fail when it differs from ref_time.dt.hour;
# report both values explicitly so the distinction is visible.
expected_index = list(range(len(df)))
if df["hour"].tolist() == expected_index:
    print("Hour column mode : sequential sample index")
elif df["hour"].tolist() == ref_time.dt.hour.tolist():
    print("Hour column mode : physical UTC hour")
else:
    print("WARNING: The hour column is neither a sequential index nor UTC hour.")
PY


# ============================================================
# 15. Completion summary
# ============================================================

print_section "Pipeline completed successfully"
printf '%-30s %s\n' "High-resolution source:" "${HIGHRES_SOURCE}"
printf '%-30s %s\n' "High-resolution target:" "${TARGET_VAR}"
printf '%-30s %s\n' "Normalized ERA5:" "${EXPORTED_LOWRES_NORM}"
printf '%-30s %s\n' "Normalized high-resolution:" "${EXPORTED_HIGHRES_NORM}"
printf '%-30s %s\n' "Normalized metadata:" "${EXPORTED_METADATA_NORM}"
printf '%-30s %s\n' "Normalization statistics:" "${EXPORTED_NORMALIZATION}"