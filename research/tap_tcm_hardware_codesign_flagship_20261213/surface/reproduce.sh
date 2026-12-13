#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x ../../../Gaussian/.venv_nn/bin/python ]]; then py=../../../Gaussian/.venv_nn/bin/python; fi
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
if [[ "${1:---verify}" == --verify ]]; then
  export P6_SURFACE_OUT="${2:-$PWD}"
  "$py" verify.py
  exit 0
fi
root="${1:?Provide a path for a new replay}"
if [[ -e "$root" ]]; then echo "Use a fresh destination for a new replay." >&2;exit 1;fi
mkdir -p "$root"
export P6_SURFACE_OUT="$(cd "$root" && pwd)"
export P6_SURFACE_CACHE="$P6_SURFACE_OUT/.scratch"
export MPLCONFIGDIR="$P6_SURFACE_CACHE/mpl"
"$py" manifest.py
for n in S1 S2; do
    "$py" acquire.py acquire "$n"
    "$py" acquire.py publish "$n"
    for tag in series point point8 coarse fine wave volume fraction; do "$py" cross.py "$n" "$tag"; done
done
for n in S1 S2; do
    for arm in S6 V16 P6 C6 T6; do "$py" fit.py "$arm" "$n"; done
done
for n in S1 S2; do
    for tag in closure calibration orthogonal score commonread; do "$py" "$tag".py "$n"; done
done
"$py" verify.py --save
"$py" clocks.py
"$py" aggregate.py
"$py" figures.py
