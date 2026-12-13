#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
py="${PYTHON:-python3}"
case "${1:---verify}" in
--verify)
   "$py" verify.py ;;
--figures)
   "$py" figures.py
   "$py" witness.py ;;
--full)
   "$py" binary.py
   "$py" oracle.py
   "$py" oracle.py plan all
   "$py" closure.py
   "$py" catalog.py
   "$py" constrained.py
   "$py" old.py
   "$py" finite.py
   "$py" risk.py
   "$py" verify.py --record
   "$py" verify.py --secants --record
   "$py" sensitivity.py
   "$py" figures.py
   "$py" witness.py ;;
*) echo 'usage: reproduce.sh [--verify | --figures | --full]' >&2; exit 2 ;;
esac
