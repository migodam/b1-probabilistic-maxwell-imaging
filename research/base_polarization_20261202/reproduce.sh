#!/usr/bin/env bash
set -euo pipefail
STUDY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$STUDY_DIR/reproduced_run}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p -- "$OUT_DIR"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUT_DIR/.mpl}"

"$PYTHON_BIN" "$STUDY_DIR/acquire.py" --output "$OUT_DIR" --workers "${FINE_WORKERS:-3}"
"$PYTHON_BIN" "$STUDY_DIR/preflight.py" --output "$OUT_DIR" --workers "${FINE_WORKERS:-4}"
"$PYTHON_BIN" "$STUDY_DIR/fine_tangent.py" --output "$OUT_DIR" --workers "${FINE_WORKERS:-2}"
"$PYTHON_BIN" "$STUDY_DIR/subcell.py" --output "$OUT_DIR" --workers "${FINE_WORKERS:-2}"
"$PYTHON_BIN" "$STUDY_DIR/experiment.py" --output "$OUT_DIR" --workers "${FIT_WORKERS:-5}"
"$PYTHON_BIN" "$STUDY_DIR/shape_metrics.py" --input "$OUT_DIR"
"$PYTHON_BIN" "$STUDY_DIR/figures.py" --input "$OUT_DIR" --figures "$OUT_DIR/figures"
