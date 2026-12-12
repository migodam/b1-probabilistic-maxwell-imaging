#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1
p="$(cd "$(dirname "$0")" && pwd)"
caseid="$1"
for arm in dbim som tsom; do
  python3 -B "$p/fit.py" main "$caseid" "$arm"
done
for arm in dbim som tsom; do
  python3 -B "$p/fit.py" angles "$caseid" "$arm"
  python3 -B "$p/readout.py" angles "$caseid" "$arm" 24
done
for grid in 24 48; do
  for arm in som tsom dbim; do
    python3 -B "$p/readout.py" main "$caseid" "$arm" "$grid"
  done
done
