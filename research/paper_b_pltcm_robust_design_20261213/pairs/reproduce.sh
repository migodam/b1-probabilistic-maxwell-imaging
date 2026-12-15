#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
case "${1:---check}" in
  --check) "$py" verify.py ;;
  --verify) "$py" verify.py --all ;;
  --figures) export PAIR_FIG="${2:?new figure directory}"; "$py" plots.py ;;
  --full)
    dest="${2:?new output directory}"
    if [ -e "$dest" ]; then echo "Choose a new output directory." >&2; exit 2; fi
    mkdir -p "$dest"
    export PAIR_OUT="$dest/data" PAIR_CACHE="$dest/cache" PAIR_FIG="$dest/figures"
    "$py" pair_core.py
    "$py" search.py
    "$py" transfer.py
    "$py" extend_search.py
    "$py" metal.py
    "$py" inventory.py
    "$py" decomposition.py
    "$py" readout.py
    "$py" additional.py
    "$py" risk.py
    "$py" verify.py --all --record
    "$py" ledger.py
    "$py" plots.py
    ;;
  *) echo "Choose --check, --verify, --figures DIR, or --full DIR." >&2; exit 2 ;;
esac
