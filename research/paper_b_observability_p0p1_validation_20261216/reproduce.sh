#!/bin/sh
# Reproduce from the distribution or rebuild from the archived designs.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
cd "$here"
root=$(CDPATH= cd ../.. && pwd -P)
k=$(basename "$here")
py=${PYTHON:-python3}
mode=${1:-replay}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ "$mode" = fresh ];then default="$root/.artifacts/${k}_repeat";else default="$root/.artifacts/$k";fi
export PAPER_B_WORK=${PAPER_B_WORK:-"$default"}
export PB_EM_STORE="$PAPER_B_WORK/em" PB_EM_PYTHON="$py"
export PB_EM_OUTPUT="$PAPER_B_WORK/field_tables"
j=${JOBS:-2}
mkdir -p "$PAPER_B_WORK/logs" "$PB_EM_OUTPUT"
case "$mode" in
 replay)
    test -f "$PAPER_B_WORK/locked_predictions.json" || { echo 'Extract the evidence archive at the repository root first.';exit 2; }
    export PAPER_B_TABLES="$PAPER_B_WORK/replay_tables"
    mkdir -p "$PAPER_B_TABLES"
    cp "$here/data/"*.csv "$PAPER_B_TABLES/"
    "$py" verify.py
    "$py" all_states.py
    "$py" analysis_tables.py
    "$py" compare_replay.py
    sh em/reproduce_em.sh summary
    ;;
 fresh)
    export PAPER_B_TABLES="$PAPER_B_WORK/tables" PAPER_B_FIG="$PAPER_B_WORK/figures"
    mkdir -p "$PAPER_B_TABLES" "$PAPER_B_FIG"
    cp "$here/data/schedules.csv" "$PAPER_B_TABLES/"
    "$py" generate.py "$j"
    "$py" nominal.py 1
    "$py" check_inverse.py
    "$py" estimate.py "$j"
    "$py" evaluate.py
    sh em/reproduce_em.sh generate
    "$py" charge.py L1 L2 L3 L2r
    "$py" check_charge.py sphere16 C1 C2 C3 C2r
    "$py" check_charge.py fd C1 C2 C3
    "$py" matched_check.py
    "$py" field_batch.py
    "$py" older.py
    "$py" power_test.py
    "$py" tighten.py L1 L2
    "$py" joint_search.py L3 L2 L1
    "$py" relaxation.py L3 L2 L1
    "$py" further.py
    "$py" last_bounds.py
    "$py" tighten.py
    "$py" analysis_tables.py
    "$py" diagnostics.py
    "$py" verify.py
    "$py" all_states.py
    "$py" accounting.py
    "$py" plots.py
    "$py" results_figures.py
    "$py" directions_plot.py
    "$py" explore.py "$PAPER_B_WORK/explore.html"
    ;;
 figures)
    export PAPER_B_FIG="$PAPER_B_WORK/figures"
    "$py" plots.py
    "$py" results_figures.py
    "$py" directions_plot.py
    "$py" explore.py "$PAPER_B_WORK/explore.html"
    ;;
 *) echo 'Usage: sh reproduce.sh [replay|fresh|figures]';exit 2;;
esac
