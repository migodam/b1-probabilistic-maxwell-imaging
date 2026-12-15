#!/usr/bin/env bash
# Run against the archived adjacent Pillar 2 tree. Set PYTHON to a suitable interpreter.
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
P="${PYTHON:-python3}"
D="$(cd "$(dirname "$0")" && pwd)"
case "${1:---verify}" in
  --verify) "$P" "$D/audit.py";;
  --figure) "$P" "$D/draw.py" "${2:-$D/cross.svg}";;
  --full)
    : "${2:?supply a fresh output directory}"
    mkdir "$2"
    export B2_OUT="$(cd "$2" && pwd)"
    "$P" "$D/cavities.py"
    "$P" "$D/certify.py"
    "$P" "$D/continuum.py"
    "$P" "$D/lower.py"
    "$P" "$D/match.py"
    "$P" "$D/retry.py"
    "$P" "$D/audit.py" --all
    "$P" "$D/draw.py" "$B2_OUT/cross.svg"
    ;;
  *) echo 'Use --verify, --figure [path.svg], or --full new_directory' 1>&2; exit 2;;
esac
