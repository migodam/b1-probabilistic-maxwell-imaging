#!/bin/sh
set -eu
v="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
cd "$v/../.."
base="$PWD/.artifacts/$(basename "$v")"
interpreter="${TMTT_PYTHON:-python3}"
if [ -z "${TMTT_PYTHON:-}" ] && [ -x "$PWD/Gaussian/.venv_nn/bin/python" ]; then
    interpreter="$PWD/Gaussian/.venv_nn/bin/python"
fi
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$base/deps:$v:$PWD/research/pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212"
if ! "$interpreter" -B -c 'import numpy, scipy, matplotlib, skrf' >/dev/null 2>&1; then
    mkdir -p "$base/deps"
    "$interpreter" -m pip install --target "$base/deps" -r "$v/requirements.txt"
fi
export TMTT_ARRAY_PYTHON="$interpreter"
mode="${1:-replay}"
case "$mode" in
 replay|rf) work="${TMTT_OUT:-$base/replay}";export TMTT_RUN="$base";array=replay;;
 fresh) work="${TMTT_OUT:-$base/replicate}";export TMTT_RUN="$work";array=rebuild
    if [ -e "$work/blind/acquired.json" ]; then echo "Select an unused TMTT_OUT for a new acquisition" >&2;exit 1;fi;;
 *) echo "replay | rf | fresh" >&2; exit 2;;
esac
export TMTT_TABLES="$work/tables" TMTT_FIG="$work/figures" MPLCONFIGDIR="$work/mpl"
export TMTT_ARRAY_STORE="${TMTT_ARRAY_STORE:-$TMTT_RUN/arrays}"
mkdir -p "$work/array_src" "$TMTT_TABLES"
cp -R "$v/arrays/." "$work/array_src/"
run() { echo "Running $*"; "$interpreter" -B "$v/$@"; }
if [ "$mode" = fresh ]; then
    mkdir -p "$work/raw"
    cp -R "$base/raw/." "$work/raw/"
    run acquire.py
    for b in blind legacy fault; do run predict.py "$b" 2; done
    run sources.py
    run guide.py
    run classical.py
    run review.py control
    run real.py
    run additive.py
    run chord.py
    run scattering.py
    run scalable.py
    run sensitivity.py
    run stress.py
fi
run score.py blind legacy fault
run review.py historical review dense_fault
run sensitivity.py replay
"$interpreter" -B -c 'from stress import score;score("mems");score("multi");import classical; classical.score()'
run validate.py
if [ "$mode" != rf ]; then
    sh "$work/array_src/reproduce_arrays.sh" "$array"
fi
export TMTT_ARRAY_TABLES="$work/array_src"
run figures.py
echo "Results in $work"
