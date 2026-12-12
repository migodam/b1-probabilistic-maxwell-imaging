#!/bin/sh
# Recompute in a fresh directory. Never overwrite published arrays.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$here"
py=${PYTHON:-python3}
if [ -z "${PYTHON:-}" ] && [ -x "$here/../../Gaussian/.venv_nn/bin/python" ]; then
    py="$here/../../Gaussian/.venv_nn/bin/python"
fi
py=$("$py" -c 'import sys; print(sys.executable)')
export PYTHON="$py" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
case ${1:---verify} in
  --verify)
    "$py" verify.py
    sh surface/reproduce.sh --verify
    exit 0 ;;
  --full) ;;
  *) echo "usage: $0 [--verify | --full [output-parent]]" >&2;exit 2 ;;
esac
base=${2:-"$here/../../.artifacts/$(basename "$here")"}
mkdir -p "$base"
base=$(cd "$base" && pwd)
dest=$(mktemp -d "$base/replay.XXXXXXXX")
echo "Replay directory: $dest"
export MPLCONFIGDIR="$dest/mpl"
study="$dest/research/$(basename "$here")"
mkdir -p "$study/data" "$study/figures" "$study/legacy/results"
cp ./*.py ./rwg_kernel.cpp ./explore.template "$study/"
cp data/codes.npy data/parents.npz "$study/data/"
cp legacy/*.py "$study/legacy/"
cp -R legacy/inputs "$study/legacy/"
cd "$study"
( cd legacy && "$py" replay.py && "$py" plot_legacy.py && "$py" plot_modes.py )
"$py" pec_check.py
"$py" pec_auxiliary.py
"$py" pec_check.py --strip
"$py" wall.py
"$py" scan.py
"$py" pec_check.py --assembly
"$py" fixtures.py
"$py" modes.py
"$py" poles.py
"$py" inversion.py acquire
"$py" inversion.py fit
"$py" inversion.py score
"$py" extra.py
"$py" modes.py --matched
"$py" robustness.py
"$py" finer.py
"$py" verify.py --waves
"$py" plots.py
"$py" explore.py
sh "$here/surface/reproduce.sh" "$study/surface"
echo "Reproduced arrays and figures: $study"
