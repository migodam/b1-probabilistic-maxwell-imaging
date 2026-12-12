#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1
p="$(cd "$(dirname "$0")" && pwd)"
for arm in som tsom dbim; do
  for caseid in target-01 target-03; do
    nice -n 19 python3 -B "$p/readout.py" main "$caseid" "$arm" 48
  done
done
