#!/bin/sh
# Run from the project root or from the extracted standalone evidence archive.
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
Q=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
PY=${P7_PYTHON:-python3}
MODE=${1:-replay}
DATA=${2:-evidence}
OUT=${3:-rebuilt}
mkdir -p "$OUT/expanded"
case "$MODE" in
  fresh)
    mkdir -p "$DATA"
    "$PY" "$Q/test_dev.py"
    "$PY" "$Q/generate.py" "$DATA"
    "$PY" "$Q/poles.py" "$DATA"
    "$PY" "$Q/scan.py" "$DATA"
    "$PY" "$Q/terminal.py" "$DATA"
    "$PY" "$Q/polish.py" "$DATA"
    "$PY" "$Q/local_metrics.py" "$DATA"
    "$PY" "$Q/scan.py" "$DATA" --oracle
    "$PY" "$Q/terminal.py" "$DATA" --oracle
    "$PY" "$Q/polish.py" "$DATA" --oracle
    "$PY" "$Q/roundoff.py" "$DATA"
    "$PY" "$Q/realtime.py" "$DATA" "$OUT"
    "$PY" "$Q/host.py" "$DATA" "$OUT"
    "$PY" "$Q/expanded_run.py" collect "$DATA"
    "$PY" "$Q/expanded_run.py" fit "$DATA"
    "$PY" "$Q/particles.py" "$DATA"
    "$PY" "$Q/ensemble_run.py" "$DATA"
    ;;
  replay)
    SESSION=$(mktemp -d "$OUT/.pec_check_XXXXXX")
    trap 'rm -rf -- "$SESSION"' EXIT
    "$PY" "$Q/bundle.py" stage "$DATA" "$SESSION"
    DATA="$SESSION"
    for f in timing_replay.csv timing_replay_summary.csv replay_check.json host.csv; do
      if [ "$OUT" != "$Q" ]; then cp "$Q/$f" "$OUT/$f"; fi
    done
    "$PY" "$Q/local_metrics.py" "$DATA"
    ;;
  time)
    "$PY" "$Q/realtime.py" "$DATA" "$OUT"
    "$PY" "$Q/host.py" "$DATA" "$OUT"
    exit 0
    ;;
  *) echo 'Use replay, fresh or time.' >&2; exit 2 ;;
esac
"$PY" "$Q/scoring.py" "$DATA" "$OUT"
"$PY" "$Q/paired.py" "$OUT"
"$PY" "$Q/diagnose.py" "$DATA" "$OUT"
"$PY" "$Q/panels.py" "$DATA" "$OUT"
"$PY" "$Q/expanded_score.py" "$DATA" "$OUT"
"$PY" "$Q/ensemble_score.py" "$DATA" "$OUT"
"$PY" "$Q/stable.py" "$DATA" "$OUT"
"$PY" "$Q/feedback_panel.py" "$DATA" "$OUT"
