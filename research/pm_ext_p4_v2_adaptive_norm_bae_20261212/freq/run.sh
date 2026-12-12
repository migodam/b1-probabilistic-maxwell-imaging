#!/bin/sh
set -eu
D=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
PYTHON=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-score}" in
    generate)
        "$PYTHON" -B "$D/prepare.py"
        ;;
    fit)
        "$PYTHON" -B "$D/check_mechanism.py"
        "$PYTHON" -B "$D/front_v2.py"
        "$PYTHON" -B "$D/infer.py"
        ;;
    full)
        "$PYTHON" -B "$D/prepare.py"
        "$PYTHON" -B "$D/check_mechanism.py"
        "$PYTHON" -B "$D/front_v2.py"
        "$PYTHON" -B "$D/infer.py"
        ;;
    score) ;;
    *) echo 'Run with generate, fit, full or score' >&2; exit 2 ;;
esac
case "${1:-score}" in
    full|score)
        "$PYTHON" -B "$D/score.py"
        "$PYTHON" -B "$D/verify.py"
        "$PYTHON" -B "$D/holdout_check.py"
        "$PYTHON" -B "$D/single_check.py"
        "$PYTHON" -B "$D/plots.py"
        "$PYTHON" -B "$D/resonance.py"
        ;;
esac
