#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_exec=${PYTHON:-"$root/Gaussian/.venv_nn/bin/python"}
if [ ! -x "$python_exec" ] && [ -z "${PYTHON:-}" ]; then python_exec=python3; fi
data="${PM_CODE_RUN:-$root/.artifacts/pm_ext_p4_noise_norm_bae_20261212/c_codes}"
case "${1:-full}" in
   full)
     if [ -d "$data/predictions" ]; then
       echo "Use a fresh PM_CODE_RUN directory for full runs, or pass resume or score." >&2
       exit 1
     fi
     "$python_exec" "$here/inject.py"
     "$python_exec" "$here/check.py"
     "$python_exec" "$here/invert.py"
     ;;
   resume)
     "$python_exec" "$here/check.py"
     "$python_exec" "$here/invert.py"
     ;;
   score) ;;
   *) echo "Usage: $0 [full|resume|score]" >&2; exit 2 ;;
esac
"$python_exec" "$here/efficiency.py"
"$python_exec" "$here/score_codes.py"
"$python_exec" "$here/influence.py"
"$python_exec" "$here/plot_codes.py"
