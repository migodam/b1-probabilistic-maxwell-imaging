#!/bin/sh
set -eu
src=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
py=${PB_EM_PYTHON:-python3}
dest=${PB_EM_OUTPUT:-"$src"}
mkdir -p "$dest"
mode=${1:-summary}
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  one)
    if [ "$#" -eq 0 ]; then set -- S1 L2p 3000 sphere; fi
    exec "$py" -Bu "$src/em_replay.py" --one "$@";;
  summary|check|from_mesh|generate) ;;
  *) echo 'Use summary, one [S1 L2p 3000 sphere], check, from_mesh or generate.' >&2;exit 2;;
esac
if [ "$mode" = generate ];then
    "$py" -Bu "$src/em_mesh.py" --level L1 L2 L3 L2r
fi
if [ "$mode" = generate ] || [ "$mode" = from_mesh ];then
    "$py" -Bu "$src/em_run.py" --fields --level L1 L2 L3
    "$py" -Bu "$src/em_augmented.py" --fields --level L2p L4
    "$py" -Bu "$src/em_augmented.py" --fields --level L2r
    "$py" -Bu "$src/em_volume.py" --fields --level L1 L2 L3 L2p
fi
if [ "$mode" != summary ];then
    "$py" -Bu "$src/em_checks.py" --out "$dest"
    "$py" -Bu "$src/em_derivative.py" --out "$dest"
    "$py" -Bu "$src/em_replay.py" --check-lu --out "$dest"
fi
"$py" -Bu "$src/em_replay.py" --out "$dest"
