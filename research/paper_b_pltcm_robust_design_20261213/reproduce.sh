#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
export PYTHON="$(command -v "${PYTHON:-python3}")" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
n="${JOBS:-2}"
cd "$base"
py() { "$PYTHON" "$@"; }
case "${1:---verify}" in
 --verify)
   py verify_b.py
   py cross_score.py --check; py start_score.py --check; py transfer_score.py --check
   bash bounds/reproduce.sh --verify
   bash pairs/reproduce.sh --check
   bash projection/reproduce.sh --arrays ;;
 --witness) py verify_b.py --witness ;;
 --figures)
   : "${2:?specify an output directory}"
   mkdir -p "$2"; dst="$(cd "$2" && pwd)"; export PB_FIG="$dst/figures"
   py graphics_b.py; py outcomes.py; py viewer.py "$dst/explore.html" ;;
 --all)
   : "${2:?specify an absolute path for the new experiment}"
   mkdir "$2"; dst="$(cd "$2" && pwd)"
   export PB_OUT="$dst/data" PB_SCR="$dst/cache" PB_FIG="$dst/figures" P6_SCR="$dst/projection-cache"
   export PB_PROJ="$P6_SCR" PB_PROJ_DATA="$dst/projection"
   py pool_b.py "$n"; py promote.py run "$n"; py fast.py; py check_design.py check old
   py literal.py; py rescue.py; py rugged.py "$n"; py modal_retest.py "$n"
   py acquisition.py new "$n"; py acquisition.py confirm "$n"; py stress_gen.py "$n"
   py fit_b.py "$n"; py cross_fit.py "$n"
   py score_b.py all; py cross_score.py; py start_fit.py "$n"; py start_score.py
   bash projection/reproduce.sh --full "$dst/projection"
   py transfer_gen.py "$n"; py transfer_fit.py "$n"; py transfer_score.py
   py joint_bound.py; py verify_b.py; py cross_score.py --check; py start_score.py --check; py transfer_score.py --check
   bash bounds/reproduce.sh --full "$dst/bounds"
   bash pairs/reproduce.sh --full "$dst/pairs"
   py graphics_b.py; py outcomes.py; py viewer.py "$dst/explore.html"
   py costs.py ;;
 *) echo 'Use --verify, --witness, --figures DIRECTORY, or --all NEW_ABSOLUTE_DIRECTORY' >&2; exit 2 ;;
esac
