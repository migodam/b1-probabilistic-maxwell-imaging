#!/bin/sh
# Invoke in any directory. Does not overwrite sealed predictions.
set -eu
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"
py="${PYTHON:-$root/Gaussian/.venv_nn/bin/python}"
case "${1:-both}" in
  new|confirm) batches="$1" ;;
  both) batches="new confirm" ;;
  *) echo "usage: $0 [new|confirm|both] [output_directory]" >&2; exit 2 ;;
esac
scratch="${P6_SCR:-$root/.artifacts/tap_tcm_hardware_codesign_flagship_20261213}/shape"
out="${2:-$scratch/replay-$(date '+%Y%m%d-%H%M%S')}"
mkdir -p "$out"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$scratch/mpl"
"$py" geometry.py
for group in $batches; do
    "$py" run.py "$group" S1 S2 S3 --out "$out"
    "$py" verify.py "$group" S1 S2 S3 --out "$out"
    "$py" summarize.py "$group" S1 S2 S3 --out "$out"
done
echo "Replay directory $out"

