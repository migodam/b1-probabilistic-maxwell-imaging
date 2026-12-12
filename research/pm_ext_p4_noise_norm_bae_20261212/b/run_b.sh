#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(CDPATH='' cd "$here/../../.." && pwd)
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if [ -z "${PYTHON:-}" ]; then
    if [ -x "$root/Gaussian/.venv_nn/bin/python" ]; then PYTHON="$root/Gaussian/.venv_nn/bin/python"; else PYTHON=python3; fi
fi
export PM_B_OUT="${PM_B_OUT:-$root/.artifacts/pm_ext_p4_noise_norm_bae_20261212/b_repro}"
export PM_B_RESULTS="${PM_B_RESULTS:-$PM_B_OUT/results}"
export MPLCONFIGDIR="$PM_B_OUT/mpl"
mkdir -p "$PM_B_OUT" "$PM_B_RESULTS"
if [ ! -f "$PM_B_OUT/b_seal.json" ]; then
    "$PYTHON" -B "$here/b_fit.py"
    "$PYTHON" -B "$here/b_seal.py"
fi
"$PYTHON" -B "$here/b_score.py"
"$PYTHON" -B "$here/b_replay.py"
"$PYTHON" -B "$here/b_figures.py"
