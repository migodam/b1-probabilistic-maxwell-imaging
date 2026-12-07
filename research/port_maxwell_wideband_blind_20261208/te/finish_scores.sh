#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
te_python=${TE_PYTHON:-../../../Gaussian/.venv_nn/bin/python}
"$te_python" dispatch.py score --workers 2 --tag resume180 --case TEWB03 TEWB06 TEWB09 --grid 180 240 --budget 180
if [ ! -s native_holdout/remaining_refined_180.json ]; then
    "$te_python" native_holdout.py --case TEWB03 TEWB06 TEWB09 --grid 120 180 --tag remaining_refined
fi
"$te_python" native_holdout.py --merge priority_refined remaining_refined --tag all_refined
"$te_python" figures.py
"$te_python" dispatch.py score --workers 2 --tag resume_prefix --grid 180 240 --budget 30 90
"$te_python" figures.py
"$te_python" verify_scores.py
