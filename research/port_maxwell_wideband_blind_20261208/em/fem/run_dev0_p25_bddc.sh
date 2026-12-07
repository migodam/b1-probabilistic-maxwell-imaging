#!/bin/sh
# The optional first argument is the guard's physical memory ceiling in GiB.
set -eu
cd "$(dirname "$0")"
py=../../../../Gaussian/.venv_nn/bin/python
export PYTHONPATH="$PWD/runtime/lib/python3.13/site-packages:$PWD/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=2
out=dev0_gap025_p25_bddc_T100
"$py" guard_run.py "$out" "${1:-6.5}" "$py" -u scattered.py \
  --threads 2 --gap .025 --order 2 --target_order 4 --enrich_radius 1.15 \
  --shell_order 5 --h .26 --h_target .05 --cheb 25 --vox 75 --quad 9 \
  --surface_order 15 --quadratic_interp --fit_shoulders --volume_born \
  --condense --symmetric --bddc --inverse sparsecholesky --block T100 --out "$out"
"$py" compare_dev.py dev0_gap025_p24.npz "$out.npz" --gap .025 --block T100 --out dev0_gap025_p24_vs_p25_bddc.json
