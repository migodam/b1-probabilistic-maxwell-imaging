#!/usr/bin/env bash
set -euo pipefail
for lev in "$@"
do
for op in outer reaction full
do
args=()
if [[ $op == full ]]; then args=(--modes D); fi
echo "$lev $op $(date)"
"$py" -Bu fem/"$op".py --grids "$lev" --layouts S2 S1 "${args[@]}"
done
done
