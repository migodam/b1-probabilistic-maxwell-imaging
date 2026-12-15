#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export P6_SCR="${P6_SCR:-$PWD/../../../.artifacts/paper_b_pltcm_robust_design_20261213/projection}"
P="${PYTHON:-python3}"
case "${1:---arrays}" in
    --arrays)
        "$P" readback.py
        "$P" lot_verify.py ;;
    --full)
        : "${2:?supply a new output directory}"
        if [ -e "$2" ]; then echo 'Please use a new directory.' >&2; exit 2; fi
        mkdir -p "$2"
        export PROJ_OUT="$(cd "$2" && pwd)"
        "$P" geometry.py
        "$P" tangent.py
        "$P" fit.py
        "$P" offline.py
        "$P" readback.py
        "$P" plot.py
        "$P" generate_lots.py
        "$P" lots_fit.py
        "$P" lots_score.py
        "$P" lot_verify.py
        "$P" lot_plot.py ;;
    *) exit 2 ;;
esac
