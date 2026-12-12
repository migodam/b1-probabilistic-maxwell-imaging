#!/usr/bin/env bash
# Run from any directory. Choose Python by setting PYTHON. Target arrays only enter the offline stage.
set -euo pipefail
cd "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=${PYTHON:-"$PWD/../../../Gaussian/.venv_nn/bin/python"}
if [[ ! -x "$PY" ]] && ! command -v "$PY" >/dev/null; then PY=python3; fi
task=${1:-all}
function run_modal_script() { "$PY" "$@"; }
function run_modal_core() {
    run_modal_script bare.py
    run_modal_script splitting.py
    run_modal_script prediction.py original
    run_modal_script prediction.py originalB
    run_modal_script prediction.py fin
    for key in kite C_joint D_baseline D_combined E_mobile; do run_modal_script prediction.py "$key"; done
    run_modal_script trajectory.py original
    run_modal_script trajectory.py square
    run_modal_script trajectory.py fin data/fin_config.json
    run_modal_script controls.py
    run_modal_script cross_terms.py kite C_joint D_baseline D_combined E_mobile
    run_modal_script mirror.py kite C_joint D_baseline D_combined E_mobile
}
function run_modal_offline() { run_modal_script attribution.py C_joint D_baseline D_combined E_mobile; }
function run_modal_figures() {
    run_modal_script graphics.py
    run_modal_script symmetry_plot.py
    run_modal_script fields_plot.py
    run_modal_script mobile.py
    run_modal_script decomposition_plot.py
}
case "$task" in
    all) run_modal_core; run_modal_offline; run_modal_figures; run_modal_script audit.py ;;
    core) run_modal_core ;;
    offline) run_modal_offline ;;
    figures) run_modal_figures ;;
    audit) run_modal_script audit.py ;;
    *) printf '%s\n' 'Usage: bash reproduce.sh [all|core|offline|figures|audit]' >&2; exit 2 ;;
esac
