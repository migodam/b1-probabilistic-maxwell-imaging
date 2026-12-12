#!/bin/sh
# Run from any directory. All regenerated tables live in an isolated output tree.
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
PY=${P7_PYTHON:-python3}
MODE=${1:-replay}
DEST=${2:-p7v2_rebuilt}
JOBS=${JOBS:-2}
FAST=${P7_SIMD:-0}
export P7_SIMD=0
unset P7_RUN P7V2_MAIN P7V2_RUN P7_PARENT P7V1_RUN P7V2_BACKEND
case "$MODE" in
  replay|fit|fresh) stage=$MODE ;;
  fields|timing|router) stage=replay ;;
  *) echo 'Modes: replay, fit, fresh, fields, timing, router' >&2;exit 2 ;;
esac
"$PY" "$HERE/bundle.py" --stage "$DEST" --mode "$stage"
root=$(CDPATH='' cd -- "$DEST" && pwd)
U="$root/research/pm_ext_p7_v2_realtime_adaptive_oed_20261212"
W="$root/.artifacts/pm_ext_p7_v2_realtime_adaptive_oed_20261212"
export P7V2_RUN="$W"
run_study () { name=$1; shift; "$PY" -u "$U/$name.py" "$@"; }
if [ "$MODE" = router ]; then
    run_study router
    run_study router_plot
    exit 0
fi
if [ "$MODE" = fields ]; then
    run_study fields_v2
    exit 0
fi
if [ "$MODE" = timing ]; then
    run_study host build
    run_study hot native_load.csv 3
    run_study host clock
    run_study timing_plot
    exit 0
fi
run_study test_study
if [ "$MODE" = fresh ]; then
    run_study sparse_open
    run_study prepare
    run_study collect
    run_study nofeedback collect
    run_study host build
    run_study host capture
    run_study wiring/wire design
    run_study wiring/wire collect
fi
run_study ledger
if [ "$MODE" = replay ]; then run_study replica_check; fi
if [ "$MODE" != replay ]; then
    export P7V2_BACKEND="recomputed-$(uname -m)"
    if [ "$FAST" = 1 ]; then
        src="$root/research/pm_ext_p7_adaptive_codebook_20261212/green12.cpp"
        if [ "$(uname -s)" = Darwin ]; then
            ${CXX:-clang++} -O3 -ffp-contract=fast -std=c++17 -dynamiclib "$src" -o "$W/green12.dylib"
        else
            ${CXX:-c++} -O3 -ffp-contract=fast -std=c++17 -shared -fPIC "$src" -o "$W/green12.dylib"
        fi
        mkdir -p "$W/native"
        cp "$W/green12.dylib" "$W/native/green12.dylib"
        run_study test_green
        export P7_SIMD=1
    fi
    "$PY" -u "$U/batch.py" --indices 0 1 2 3 4 5 6 7 8 9 10 11 --jobs "$JOBS"
    run_study nofeedback solve --jobs "$JOBS"
    "$PY" -u "$U/native_fit.py" --jobs "$JOBS"
    for task in solve refine seal; do run_study wiring/wire "$task"; done
    "$PY" -u "$U/complete_open.py" --jobs "$JOBS"
    run_study nofeedback seal
    run_study run_open seal
    run_study native_fit --seal
    export P7_SIMD=0
fi
run_study run_open verify
run_study wiring/wire verify
run_study complete_open --report
run_study assess
run_study stats_open
run_study information
run_study summaries
run_study basins
if [ "$MODE" = replay ]; then
    run_study postfit
    run_study basin_plot
fi
run_study phase
run_study material_plots
if [ "$MODE" != fresh ]; then run_study timing_plot; fi
if [ -n "${P7V2_PEC:-}" ]; then
    run_study pec_check
    run_study viewer
fi
echo "Recalculated data in $U/evidence"

