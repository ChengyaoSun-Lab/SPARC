#!/usr/bin/env bash
# Independent DLPFC preprocessing + training; never invokes another cohort.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
CONFIG="config/DLPFC.ini"
DATA_ROOT="data"
RUN_ROOT="."
SKIP_PREPROCESS=0
DATASETS="151507,151508,151509,151510,151669,151670,151671,151672,151673,151674,151675,151676"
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
        --datasets)
            [[ $# -ge 2 ]] || { echo "Missing datasets" >&2; exit 2; }
            DATASETS="$2"; shift 2 ;;
        --epochs|--seed|--gpu-id|--output-dir|--checkpoint-selection|--kmeans-n-init)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            TRAIN_ARGS+=("$1" "$2"); shift 2 ;;
        --no-plots)
            TRAIN_ARGS+=("$1"); shift ;;
        --skip-preprocess) SKIP_PREPROCESS=1; shift ;;
        --help|-h)
            echo "Usage: bash DLPFC.sh [--config FILE] [--data-root DIR] [--run-root DIR]"
            echo "  [--epochs N] [--seed N] [--gpu-id N] [--output-dir NEW_DIR]"
            echo "  [--checkpoint-selection best_ari|last] [--kmeans-n-init auto|N]"
            echo "  [--skip-preprocess] [--datasets IDS] [--no-plots]"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
PREP_ARGS=(--config "$CONFIG" --data-root "$DATA_ROOT"
           --output-root "$RUN_ROOT/generate_data/DLPFC" --datasets "$DATASETS")
TRAIN_ARGS+=(--run-path "$RUN_ROOT" --datasets "$DATASETS")
if ((SKIP_PREPROCESS)); then PREP_ARGS+=(--validate-only); fi
if [[ -n "${SPARC_PYTHON:-}" ]]; then
    PYTHON_CMD=("$SPARC_PYTHON")
else
    PYTHON_CMD=(uv run --frozen python)
fi
"${PYTHON_CMD[@]}" DLPFC_generate_data.py "${PREP_ARGS[@]}"
"${PYTHON_CMD[@]}" train_DLPFC.py --config "$CONFIG" "${TRAIN_ARGS[@]}"
