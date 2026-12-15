#!/bin/sh
# Run from the package or a B1 checkout. PAPER_C_DATA is the location of the frozen input release.
set -eu
cd "$(dirname "$0")"
here=$(pwd -P)
root=$(cd ../.. && pwd -P)
py=${PYTHON:-python3}
if [ -z "${PYTHON:-}" ] && [ -x "$root/Gaussian/.venv_nn/bin/python" ]; then py="$root/Gaussian/.venv_nn/bin/python"; fi
py=$("$py" -c "import sys;print(sys.executable)")
src=${PAPER_C_DATA:-"$root/.artifacts/paper_c_interventions_20261215"}
mode=${1:-replay}
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export C4_PYTHON="$py"
out=${PAPER_C_WORK:-"$root/.artifacts/paper_c_interventions_20261215_replay"}
mkdir -p "$out/tables" "$out/em_tables"
export PAPERC_TABLES="$out/tables" PAPERC_FIG="$out/figures" C4_EM_REPORT="$out/em_tables"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$out/mpl}"
case "$mode" in
  replay)
    export PAPERC_OUT="$src" C4_EM_STORE="$src/em3d"
    cp "$here"/evidence/*.csv "$out/tables/"
    "$py" verify.py
    sh em3d/reproduce_em.sh replay
    ;;
  fresh)
    export PAPERC_OUT="$out/raw" C4_EM_STORE="$out/raw/em3d"
    "$py" minimum.py --acquire
    "$py" fixed_lc.py --acquire
    "$py" certificate.py
    "$py" prospective.py acquire predict score
    "$py" scan.py
    "$py" velocity.py
    "$py" access.py acquire predict score
    "$py" pooled.py predict score
    "$py" dense_monitor.py predict score
    sh em3d/reproduce_em.sh regenerate
    "$py" lc_field.py --acquire
    "$py" verify.py
    ;;
  one)
    export C4_EM_STORE="$src/em3d"
    sh em3d/reproduce_em.sh one fine 4 slot series
    exit 0
    ;;
  *) echo 'Usage: sh reproduce.sh [replay|fresh|one]' >&2; exit 2 ;;
esac
"$py" figures.py
printf 'Tables and figures written to %s\n' "$out"
