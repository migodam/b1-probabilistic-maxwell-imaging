#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-"$root/Gaussian/.venv_nn/bin/python"}
if [ ! -x "$py" ] && [ -z "${PYTHON:-}" ]; then py=python3; fi
invoke_code_step() {
  nice -n 8 "$py" -B "$here/$1.py"
}
case "${1:-full}" in
  full)
    invoke_code_step prepare
    invoke_code_step pilot
    invoke_code_step detect
    ;;
  resume)
    invoke_code_step pilot
    invoke_code_step detect
    ;;
  score) ;;
  verify)
    invoke_code_step verify_pilot
    exit 0
    ;;
  *) echo "Usage: $0 [full|resume|score|verify]" >&2; exit 2 ;;
esac
invoke_code_step score_detector
invoke_code_step diagnose
invoke_code_step plot
