#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
py=${PYTHON:-${PY:-python3}}
if [ -z "${PYTHON:-}" ] && [ -z "${PY:-}" ] && [ -x "$here/../../../Gaussian/.venv_nn/bin/python" ]; then
    py="$here/../../../Gaussian/.venv_nn/bin/python"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [ "${1:-}" = '--verify' ]; then
    "$py" "$here/verify.py"
    exit
fi
# An output directory can be supplied without modifying any archived file.
run=${1:-"$here/replay"}
mkdir -p "$run/data" "$run/figures"
cp "$here"/*.py "$run/"
if [ ! -e "$run/archive" ]; then
    ln -s "$here/archive" "$run/archive"
fi
"$py" "$run/check.py"
"$py" "$run/fit.py" pmchwt
"$py" "$run/fit.py" fft
"$py" "$run/audit.py" pmchwt
"$py" "$run/audit.py" fft
"$py" "$run/fit.py" quantized
"$py" "$run/audit.py" quantized
"$py" "$run/post.py"
"$py" "$run/figures.py"
"$py" "$run/verify.py"
