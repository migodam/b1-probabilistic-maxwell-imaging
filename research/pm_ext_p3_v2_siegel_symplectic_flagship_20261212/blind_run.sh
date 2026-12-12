#!/bin/bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
cd "$base/../.."
py="${PYTHON:-Gaussian/.venv_nn/bin/python}"
out="${P3V2_OUT:-.artifacts/$(basename "$base")}"
for stage in 0 1
do
  "$py" -u "$base/blind.py" "$stage" 0 2 > "$out/solver${stage}a.log" 2>&1 &
  arm1=$!
  "$py" -u "$base/blind.py" "$stage" 1 2 > "$out/solver${stage}b.log" 2>&1 &
  arm2=$!
  code=0
  wait "$arm1" || code=1
  wait "$arm2" || code=1
  if [[ "$code" == 1 ]]
  then
    tail -12 "$out/solver${stage}"*.log
    exit 1
  fi
  "$py" "$base/blind.py" seal "$stage"
  echo "Sealed $stage"
done
