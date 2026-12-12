#!/bin/sh
# Set PYTHON to a Python 3.13 interpreter with the upstream pinned packages.
set -eu
D=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
PYTHON=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
stability=full
case "${1:-full}" in
  full)
    "$PYTHON" -B "$D/generate.py"
    "$PYTHON" -B "$D/front.py"
    "$PYTHON" -B "$D/check_model.py"
    "$PYTHON" -B "$D/solve.py"
    ;;
  stability) ;;
  score) stability=score ;;
  *) echo "Usage: sh run_all.sh [full|stability|score]" >&2; exit 2;;
esac
"$PYTHON" -B "$D/score.py"
"$PYTHON" -B "$D/stability.py" "$stability"
"$PYTHON" -B "$D/diagnose.py"
"$PYTHON" -B "$D/plot.py"
