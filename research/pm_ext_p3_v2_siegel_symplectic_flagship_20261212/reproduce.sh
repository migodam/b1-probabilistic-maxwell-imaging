#!/bin/bash
# Run in a freshly unpacked copy. Saved parent observations are never regenerated.
set -euo pipefail
v="$(cd "$(dirname "$0")" && pwd)"
cd "$v/../.."
py="${PYTHON:-python3}"
old="$PWD/.artifacts/$(basename "$v")"
export PYTHONDONTWRITEBYTECODE=1
mode="${1:-audit}"
case "$mode" in
 audit)
    "$py" "$v/audit.py"
    "$py" "$v/calibration/audit_rf.py"
    "$py" "$v/joint.py"
    "$py" "$v/intrinsic.py" ;;
 score)
    "$py" "$v/edge_run.py" score
    "$py" "$v/edge_run.py" revision score
    "$py" -c 'import sys;sys.path.insert(0,sys.argv[1]);import geodesic;geodesic.score()' "$v"
    "$py" "$v/certify.py"
    "$py" "$v/relative.py"
    "$py" "$v/score.py"
    "$py" "$v/transfer.py" check8 reanchor
    "$py" -c 'import sys;sys.path.insert(0,sys.argv[1]);import equal_time;equal_time.evaluate()' "$v" ;;
 figures)
    for s in figures comparisons diagnostics slices render;do "$py" "$v/$s.py";done
    "$py" "$v/calibration/figures_rf.py" ;;
 fresh)
    export P3V2_OUT="${P3V2_OUT:-$old/fresh}"
    export P3V2_TABLES="${P3V2_TABLES:-$P3V2_OUT/tables}"
    mkdir -p "$P3V2_OUT/edge" "$P3V2_OUT/blind/vault"
    if [[ ! -d "$P3V2_OUT/edge/raw" ]];then cp -R "$old/edge/raw" "$P3V2_OUT/edge/";fi
    if [[ ! -e "$P3V2_OUT/blind/vault/seed.txt" ]];then cp "$old/blind/vault/seed.txt" "$P3V2_OUT/blind/vault/";fi
    "$py" "$v/intrinsic.py"
    "$py" "$v/npl.py"
    "$py" "$v/edge_run.py" generate run score
    "$py" "$v/edge_run.py" revision run score
    "$py" "$v/geodesic.py"
    "$py" "$v/certify.py"
    "$py" "$v/relative.py"
    "$py" "$v/cavity.py"
    "$py" "$v/cache.py"
    "$py" "$v/material.py"
    "$py" "$v/acquire.py"
    PYTHON="$py" bash "$v/blind_run.sh"
    "$py" "$v/score.py"
    "$py" "$v/transfer.py"
    "$py" "$v/equal_time.py"
    "$py" "$v/audit.py"
    export V2_RF_STORE="$P3V2_OUT/calibration"
    for script in prepare_rf solve_rf refine_rf score_rf score_refine_rf classify_rf gap_rf audit_rf;do
        "$py" "$v/calibration/$script.py"
    done ;;
 *) echo 'Usage: bash reproduce.sh [audit|score|figures|fresh]' >&2;exit 1 ;;
esac
