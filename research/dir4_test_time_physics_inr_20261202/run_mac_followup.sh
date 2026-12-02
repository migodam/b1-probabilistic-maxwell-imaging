#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../../.." && pwd)
py=${DIR4_PYTHON:-$root/Gaussian/.venv_nn/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while [ ! -f "$here/runs/mac_ablation32/seal.json" ]; do
  sleep 15
done
"$py" "$here/runner.py" --out "$here/runs/mac_grid48" --lane base --grid 48   --methods rff,rff_q3,dbim_tv,soft_cie --steps 40 --classical-steps 150 --budget 15 --workers 2 --log-lanes
"$py" "$here/runner.py" --out "$here/runs/mac_resonance_topology" --ids-file "$here/MAC_RESONANCE_IDS.txt"   --methods rff,dbim_tv,soft_cie,hard_cie,nie,som --steps 40 --classical-steps 130 --budget 12 --workers 2 --log-lanes
for start in .45 1.1; do
  "$py" "$here/runner.py" --out "$here/runs/mac_multistart_$start" --grid 32     --match shell_TM --match austria_eps4_400MHz_sparse8tx --match austria_eps5p5 --match austria_eps7     --methods rff,rff_frozen,rff_matched,fourier_matched,pixel_tv,dbim_tv --initial "$start"     --steps 40 --classical-steps 130 --budget 15 --workers 2 --log-lanes
done
"$py" "$here/runner.py" --out "$here/runs/mac_frozen_control" --grid 32   --match shell_TM --match austria_eps4_400MHz_sparse8tx --match austria_eps5p5 --match austria_eps7   --methods rff_frozen,rff_no_tv --steps 40 --classical-steps 130 --budget 15 --workers 2 --log-lanes
