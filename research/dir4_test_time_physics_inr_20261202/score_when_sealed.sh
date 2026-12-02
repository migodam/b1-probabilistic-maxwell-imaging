#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../../.." && pwd)
py=${DIR4_PYTHON:-$root/Gaussian/.venv_nn/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tag=$1
shift
source="$here/runs/$tag"
while [ ! -f "$source/seal.json" ]; do sleep 20; done
"$py" "$here/score.py" --run "$source" --out "$here/score/$tag" "$@"
