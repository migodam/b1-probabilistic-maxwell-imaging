#!/bin/sh
# Create outputs only in a new results workspace for a fresh acquisition.
set -eu
HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH='' cd -- "$HERE/../.." && pwd)
cd "$ROOT"
PYTHON=${PYTHON:-python3}
export PYTHON VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
name=pm_ext_p7_adaptive_codebook_20261212
a="$ROOT/.artifacts/$name"
mode=${1:-score}
# Run from a copy so that re-scoring never overwrites original tables, figures or costs.
if [ "${P7_CLONE:-0}" != 1 ]; then
    out=${P7_OUT:-"$ROOT/.artifacts/${name}_replay"}
    mkdir -p "$out"
    if [ -e "$out/research" ]; then echo "Existing replay directory. Set P7_OUT to another location or run inside the replay copy with P7_CLONE=1." >&2;exit 1;fi
    "$PYTHON" "$HERE/bundle.py" --clone "$out" --mode "$mode"
    export P7_CLONE=1
    unset P7_RUN P7_PARENT
    exec sh "$out/research/$name/reproduce.sh" "$mode"
fi
export P7_RUN="$a"
mkdir -p "$HERE/evidence"
case "$mode" in
    score|render) ;;
    run|audit)
        if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] && command -v clang++ >/dev/null; then
            export P7_SIMD=1
            "$PYTHON" "$HERE/simd.py"
            "$PYTHON" "$HERE/validation.py"
        else
            export P7_SIMD=0
            echo "Using SciPy reference convolution. Timings and stopping paths will differ."
        fi
        if [ "$mode" = run ]; then
            export P7_BAND_THREADS=4
            "$PYTHON" "$HERE/acquisition.py" all
            export P7_BAND_THREADS=1
            for caps in 16 40; do
                "$PYTHON" "$HERE/solve.py" --workers "${WORKERS:-5}" --cap "$caps"
                "$PYTHON" "$HERE/solve.py" --cap "$caps" --seal
            done
            "$PYTHON" "$HERE/extend_open.py"
        fi
        "$PYTHON" "$HERE/replay_policy.py"
        "$PYTHON" "$HERE/focus.py"
        if [ "$mode" = audit ]; then
            "$PYTHON" "$HERE/check_endpoints.py"
            "$PYTHON" "$HERE/check_endpoints.py" --extra
            WORK="$a/cavity_replay" OUTPUT="$a/cavity_replay/evidence" sh "$HERE/cavity/reproduce.sh" score
            exit 0
        fi
        # The clone includes the original separated simulator inputs, no original predictions.
        "$PYTHON" "$HERE/cavity/experiment.py" "$a/cavity"
        "$PYTHON" "$HERE/cavity/extended.py" "$a/cavity" "${EXT_WORKERS:-2}"
        ;;
    *) echo 'Expected score, audit, run, or render' >&2;exit 2 ;;
esac
if [ "$mode" != render ]; then
    "$PYTHON" "$HERE/cavity/score.py" "$a/cavity" "$HERE/cavity"
    "$PYTHON" "$HERE/cavity/contrast.py" "$HERE/cavity"
    "$PYTHON" "$HERE/cavity/score_extended.py" "$a/cavity" "$HERE/cavity"
    "$PYTHON" "$HERE/cavity/audit.py" "$a/cavity" "$HERE/cavity"
    "$PYTHON" "$HERE/cavity/figures.py" "$a/cavity" "$HERE/cavity"
    "$PYTHON" "$HERE/evaluate_open.py"
    if [ "$mode" = run ]; then
        "$PYTHON" "$HERE/check_endpoints.py"
        "$PYTHON" "$HERE/check_endpoints.py" --extra
    fi
    "$PYTHON" "$HERE/latency.py"
    "$PYTHON" "$HERE/codebooks.py"
fi
"$PYTHON" "$HERE/compare.py"
"$PYTHON" "$HERE/figures.py"
"$PYTHON" "$HERE/viewer.py"
"$PYTHON" "$HERE/tables.py"
echo "Recomputed outputs in $HERE/evidence and $HERE/figures"
