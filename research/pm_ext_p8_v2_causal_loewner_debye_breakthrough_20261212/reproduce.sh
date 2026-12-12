#!/usr/bin/env bash
# Rebuilds live in a separate root. No automatic removal or remote data transfers.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
base="$PWD/../../.artifacts/$(basename "$PWD")"
export MPLCONFIGDIR="$base/mpl"
py=${PYTHON:-python3}
mode=${1:-replay}
dev=${DEVICE:-mps}
run() { "$py" -B -u "$@"; }
case "$mode" in
  full|audit)
    dest=${2:-"$base/$mode-copy"}
    run bundle.py "$([ "$mode" = full ] && echo --clean || echo --stage)" "$dest"
    dest=$(cd "$dest" && pwd)
    if [[ "$mode" == full ]]; then exec bash "$dest/research/$(basename "$PWD")/reproduce.sh" rebuild; fi
    mv "$dest/.artifacts/$(basename "$PWD")/b/readout" "$dest/.artifacts/$(basename "$PWD")/b/readout-reference"
    exec bash "$dest/research/$(basename "$PWD")/reproduce.sh" audit-copy ;;
  replay|plots|rebuild|audit-copy|controls|a|b) ;;
  *) echo 'Modes: replay, plots, controls, a, b, full [empty folder], audit [empty folder]' >&2; exit 2 ;;
esac
mkdir -p evidence figures "$base/b/trace" "$base/b/checks"
if [[ "$mode" == rebuild ]];then
  run challenge.py
  if [[ ! -f "$base/a/acquired.json" ]];then run make_challenge.py;fi
  if [[ ! -f "$base/a/sealed.json" ]];then run a_batch.py --workers 2 --expected 176;fi
  if [[ ! -f "$base/a/fresh/acquired.json" ]];then run fresh.py;fi
  if [[ ! -f "$base/a/plus/sealed.json" ]];then run a_plus.py --workers 2;fi
  if [[ ! -f "$base/a/fresh/sealed.json" ]];then run a_plus.py --workers 2 --fresh;fi
  if [[ "$dev" == mps ]];then run b_check.py;fi
  run b_acquire.py --device "$dev"
  run b_factor.py --part low --device cpu
  run b_factor.py --part high --device "$dev"
  run b_mie.py --device "$dev"
  run b_subcell.py
fi
if [[ "$mode" == rebuild || "$mode" == audit-copy || "$mode" == controls ]];then
  run b_control.py
  run b_control.py --factor
  run b_reference.py
  run b_subcell.py --score-only
  run b_tangent.py
  run b_opt_check.py --check-only --device cpu
  run b_replay_check.py
  run b_cone.py --check-only
  run subcell.py
  run information.py
  run geometry_test.py
  run region_information.py
  run region_grid.py
  if [[ "$mode" == controls ]];then exit 0;fi
fi
if [[ "$mode" == rebuild ]];then
  run b_fit.py --device "$dev"
  run b_seal.py
  run b_cone.py --device "$dev"
  run b_long.py --device "$dev"
  run b_projection.py --device "$dev"
  run b_transfer.py --device "$dev"
fi
if [[ "$mode" == rebuild || "$mode" == audit-copy ]];then run b_replay.py;fi
if [[ "$mode" != plots ]];then
  if [[ "$mode" != b ]];then
    run a_check.py
    run a_batch.py --check-only --expected 176
    run a_replay.py
    run a_plus_replay.py
    run score_a.py
    run physical_modes.py
    run interval_a.py
    run results_a.py
    run score_plus.py
    run trigger_sensitivity.py
    if [[ "$mode" == a ]];then exit 0;fi
  fi
  run b_seal.py
  run b_cone.py --seal-only
  run b_long.py --seal-only
  run b_replay.py
  run score_b.py --test
  run score_extra.py --test
  run score_b.py
  run score_extra.py --readout
  run regional_wins.py
  run readout_summary.py
  run score_transfer.py
  run score_long.py
  run b_projection.py --check-only
  run score_projection.py
  run two_point.py
  run spatial_bound.py
  run region_grid.py
  if [[ "$mode" == b ]];then run supplement_checks.py; exit 0;fi
  run verify.py
  if [[ "$mode" == replay || "$mode" == audit-copy ]];then exit 0;fi
fi
run a_plates.py
run a_stress.py
run physics_plates.py
run interface_plates.py
run b_plates.py
run limits_plates.py
run transfer_plate.py
run viewer.py
run render_site.py
