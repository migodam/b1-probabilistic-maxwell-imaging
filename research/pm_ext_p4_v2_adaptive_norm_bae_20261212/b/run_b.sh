#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(CDPATH='' cd "$here/../../.." && pwd)
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if [ -z "${PYTHON:-}" ]; then
    if [ -x "$root/Gaussian/.venv_nn/bin/python" ]; then PYTHON="$root/Gaussian/.venv_nn/bin/python"; else PYTHON=python3; fi
fi
if [ "$#" -eq 0 ]; then set -- replay; fi
exec "$PYTHON" -B "$here/reproduce.py" "$@"
