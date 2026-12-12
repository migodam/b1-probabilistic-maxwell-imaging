#!/bin/sh
# Invoke from any working directory. Replay never mutates the archived predictions.
set -eu
HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH='' cd -- "$HERE/../../.." && pwd)
PYTHON=${PYTHON:-python3}
ARCHIVE="$ROOT/.artifacts/pm_ext_p7_adaptive_codebook_20261212/cavity"
WORK=${WORK:-"$ROOT/.artifacts/pm_ext_p7_adaptive_codebook_20261212/cavity_replay"}
OUTPUT=${OUTPUT:-"$WORK/evidence"}
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [ "$WORK" = "$ARCHIVE" ]; then
    echo 'Choose a fresh replay directory.' >&2
    exit 2
fi
mkdir -p "$OUTPUT"
case "${1:-score}" in
   dev)
       "$PYTHON" "$HERE/pilot.py"
       "$PYTHON" "$HERE/audit.py" dev
       exit 0
       ;;
   score) RUN="$ARCHIVE" ;;
   resume) RUN="$WORK" ;;
   run)
       for f in config.json public.npz instrument.npz oracle_only.npz prediction_geometry.npz scoring.npz replay_check.json; do
           cp -n "$ARCHIVE/$f" "$WORK/$f"
       done
       RUN="$WORK"
       ;;
   prepare)
       "$PYTHON" "$HERE/prepare.py" "$WORK"
       RUN="$WORK"
       ;;
   *) echo 'Expected dev | score | run | prepare | resume' >&2; exit 2 ;;
esac
if [ "$RUN" != "$ARCHIVE" ] && [ ! -e "$RUN/seal.json" ]; then
    "$PYTHON" "$HERE/experiment.py" "$RUN"
fi
"$PYTHON" "$HERE/score.py" "$RUN" "$OUTPUT"
"$PYTHON" "$HERE/contrast.py" "$OUTPUT"
"$PYTHON" "$HERE/audit.py" "$RUN" "$OUTPUT"
"$PYTHON" "$HERE/figures.py" "$RUN" "$OUTPUT"
if [ "$RUN" != "$ARCHIVE" ] && [ ! -e "$RUN/extended/extended_seal.json" ]; then
    "$PYTHON" "$HERE/extended.py" "$RUN" "${EXT_WORKERS:-2}"
fi
"$PYTHON" "$HERE/score_extended.py" "$RUN" "$OUTPUT"
