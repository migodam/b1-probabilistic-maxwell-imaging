#!/usr/bin/env bash
set -eu
d="$(cd "$(dirname "$0")" && pwd)"
cd "$d/../.."
py="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JOBS="${JOBS:-2}"
case "${1:-verify}" in
  verify) "$py" -B "$d/verify_csv.py";exit 0 ;;
  full)
    export AUDIT_OUT="${AUDIT_OUT:-$PWD/.artifacts/paper_b_tap_final_audit_20261217_rebuild}"
    "$py" -B "$d/gapfield.py" --tags F18 F22 LOSS F14 F14r F18r F22r REAL --workers "$JOBS"
    "$py" -B "$d/diag_compare.py" --workers "$JOBS"
    "$py" -B "$d/gb_fem.py"
    "$py" -B "$d/loss_fd.py"
    "$py" -B "$d/ablation.py" fields --workers "$JOBS"
    "$py" -B "$d/abl_ranks.py"
    "$py" -B "$d/echo_design.py"
    "$py" -B "$d/bounds.py" RWG P7 C0 F18 F22 C03
    "$py" -B "$d/joint.py"
    "$py" -B "$d/cross_plan.py"
    "$py" -B "$d/mesh_audit.py"
    "$py" -B "$d/e5scan.py" both
    ;;
  figures) ;;
  *) echo 'Use verify, figures or full'; exit 2 ;;
esac
if [ "$1" = full ];then
  for stage in geometry checks echoes imaging; do "$py" -B "$d/ablation.py" "$stage";done
  "$py" -B "$d/e5analysis.py"
  "$py" -B "$d/paper_tables.py"
  "$py" -B "$d/register.py"
fi
"$py" -B "$d/verify_csv.py"
"$py" -B "$d/paper_figures.py"
"$py" -B "$d/manuscript.py"

