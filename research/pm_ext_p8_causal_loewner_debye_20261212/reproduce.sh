#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/../../.artifacts/$(basename "$PWD")/mpl"
py=${PYTHON:-python3}
mode=${1:-replay}
if [[ "$mode" == full ]]; then
  out=${2:-"$PWD/../../.artifacts/$(basename "$PWD")/rebuild"}
  "$py" bundle.py --clean "$out"
  exec bash "$out/research/$(basename "$PWD")/reproduce.sh" rebuild
fi
if [[ "$mode" == rebuild ]]; then
  for phase in local fit extend score; do "$py" a_run.py "$phase"; done
  "$py" repeat.py fit
  "$py" b_acquire.py --workers 3
  "$py" b_fit.py --workers 4
  "$py" b_seal.py
  "$py" b_extra.py --workers 3
  "$py" b_control.py
elif [[ "$mode" != replay && "$mode" != audit && "$mode" != plots ]]; then
  echo 'Use replay, audit, plots or full [empty directory]' >&2
  exit 2
fi
if [[ "$mode" != plots ]]; then
  "$py" a_test.py
  "$py" dense_audit.py
  "$py" repeat.py score
  "$py" fisher.py
  "$py" b_seal.py
  "$py" b_extra.py --seal-only
  "$py" b_score.py
  "$py" b_score.py --extra
  if [[ "$mode" == replay ]]; then "$py" verify.py; exit 0; fi
  "$py" b_check.py
  "$py" b_opt_check.py
  "$py" verify.py --full
  if [[ "$mode" == audit ]]; then exit 0; fi
fi
"$py" a_figures.py
"$py" b_figures.py
"$py" viewer.py
"$py" render_site.py
