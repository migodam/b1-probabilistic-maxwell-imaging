#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${DIR2_PYTHON:-../../../Gaussian/.venv_nn/bin/python}"
export PYTHONPATH="$PWD/code:$PWD"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

if [[ ! -f FROZEN_THRESHOLDS.json ]]; then
  "$python_bin" -B code/score.py calibrate development/predictions development/reference FROZEN_THRESHOLDS.json \
      --hop-supplement development/hop_corrected
fi
chmod a-w FROZEN_THRESHOLDS.json
date -u '+physical and threshold freeze %Y-%m-%dT%H:%M:%SZ'
"$python_bin" -B code/generate.py blind/public blind/reference --mode blind --workers 4
"$python_bin" -B code/run_online.py blind/public blind/reference blind/predictions --mode blind --budget 9 --workers 4
"$python_bin" -B code/run_offline.py blind/public blind/reference blind/predictions FROZEN_THRESHOLDS.json blind_scores --workers 4
"$python_bin" -B code/figures.py blind/reference blind/predictions blind_scores development/DEV_PHYSICS.json figures
