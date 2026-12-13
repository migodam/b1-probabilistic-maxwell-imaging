#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x ../../../Gaussian/.venv_nn/bin/python ]]; then
        PYTHON=../../../Gaussian/.venv_nn/bin/python
    else
        PYTHON=python3
    fi
fi
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
case "${1:---verify}" in
 --verify) "$PYTHON" audit.py ;;
 --figures) "$PYTHON" graphics.py ;;
 --modes) "$PYTHON" aggregate.py; "$PYTHON" loss.py ;;
 --bounds)
    "$PYTHON" ceiling.py
    "$PYTHON" dual.py
    "$PYTHON" qcontinuum.py
    "$PYTHON" stress.py --fresh ;;
 --all)
    "$PYTHON" aggregate.py
    "$PYTHON" loss.py
    "$PYTHON" ceiling.py
    "$PYTHON" dual.py
    "$PYTHON" qcontinuum.py
    "$PYTHON" stress.py --fresh
    "$PYTHON" audit.py --save
    "$PYTHON" graphics.py ;;
 *) echo "usage: bash reproduce.sh [--verify|--figures|--modes|--bounds|--all]"; exit 2;;
esac

