#!/usr/bin/env bash
# Independent Mouse_Brain_Sagittal_Anterior_Section preprocessing + training; never invokes another cohort.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
CONFIG="config/Mouse_Brain_Sagittal_Anterior_Section.ini"
DATA_ROOT="data"
RUN_ROOT="."
SKIP_PREPROCESS=0

TRAIN_ARGS=()
while (($#)); do
    case "$1" in
        --config|--data-root|--run-root)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            case "$1" in
                --config) CONFIG="$2" ;;
                --data-root) DATA_ROOT="$2" ;;
                --run-root) RUN_ROOT="$2" ;;
            esac
            shift 2 ;;
        --epochs|--seed|--gpu-id|--output-dir|--checkpoint-selection|--kmeans-n-init)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            TRAIN_ARGS+=("$1" "$2"); shift 2 ;;
        --skip-preprocess) SKIP_PREPROCESS=1; shift ;;
        --help|-h)
            echo "Usage: bash Mouse_Brain_Sagittal_Anterior_Section.sh [--config FILE] [--data-root DIR] [--run-root DIR]"
            echo "  [--epochs N] [--seed N] [--gpu-id N] [--output-dir NEW_DIR]"
            echo "  [--checkpoint-selection best_ari|last] [--kmeans-n-init auto|N]"
            echo "  [--skip-preprocess]"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
CACHE="$RUN_ROOT/generate_data/Mouse_Brain_Sagittal_Anterior_Section/SPARC.h5ad"
PREP_ARGS=(--config "$CONFIG" --data-root "$DATA_ROOT" --output-file "$CACHE")
TRAIN_ARGS+=(--cache-file "$CACHE")
if ((SKIP_PREPROCESS)); then PREP_ARGS+=(--validate-only); fi
if [[ -n "${SPARC_PYTHON:-}" ]]; then
    PYTHON_CMD=("$SPARC_PYTHON")
else
    PYTHON_CMD=(uv run --frozen python)
fi
"${PYTHON_CMD[@]}" generate_data_Mouse_Brain_Sagittal_Anterior_Section.py "${PREP_ARGS[@]}"
"${PYTHON_CMD[@]}" train_Mouse_Brain_Sagittal_Anterior_Section.py --config "$CONFIG" "${TRAIN_ARGS[@]}"
