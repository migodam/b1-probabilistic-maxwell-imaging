#!/bin/sh
set -eu
src=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
root=$(CDPATH= cd "$src/../../.." && pwd -P)
py=${PYTHON:-${PB_EM_PYTHON:-python3}}
mode=${1:-summary}
if [ "$#" -gt 0 ]; then shift; fi
study=paper_b_absolute_spectrum_20261216
base=${PB_ABSOLUTE:-"$root/.artifacts/$study"}
if [ "$mode" = fresh ];then
    export FEM_OUT=${FEM_OUT:-"$base/fem_rebuilt"}
else
    export FEM_OUT=${FEM_OUT:-"$base/fem"}
fi
dest=${FEM_TABLES:-"$FEM_OUT/checked"}
mkdir -p "$dest"
export FEM_BUILD="${FEM_BUILD:-$dest/compiled}"
if [ "$mode" = check ];then export FEM_RESULTS="$dest";fi
case "$mode" in
  one)
    if [ "$#" -eq 0 ];then set -- S1 D2 3000 sphere;fi
    exec "$py" -Bu "$src/verification.py" --one "$@";;
  summary|check|fresh|from_mesh) ;;
  *) echo "Use summary, one [S1 D2 3000 sphere], check, fresh or from_mesh." >&2;exit 2;;
esac
"$py" -Bu "$src/prior.py" --dest "$dest"
if [ "$mode" = fresh ];then
    "$py" -Bu "$src/outer.py" --grids 4 5 6 7
fi
if [ "$mode" = fresh ] || [ "$mode" = from_mesh ];then
    "$py" -Bu "$src/reaction.py" --grids 2 --verify
    "$py" -Bu "$src/reaction.py" --grids 2r 3 4 5 6 7
    "$py" -Bu "$src/reaction.py" --grids 2 --radius .034 --suffix _r034
    "$py" -Bu "$src/reaction.py" --grids 2 --radius .050 --suffix _r050
    "$py" -Bu "$src/reaction.py" --grids 2 --line 6 --triangle 5 --order 42 --suffix _high
    "$py" -Bu "$src/full.py" --pilot
    for l in 2 2r 3;do
        "$py" -Bu "$src/full.py" --grids "$l"
    done
    for l in 4 5 6 7;do
        "$py" -Bu "$src/full.py" --grids "$l" --modes D
    done
    "$py" -Bu "$src/mechanical.py" --grids 2r 5 6 7
    "$py" -Bu "$src/shape_check.py" --grids 2r 5
    "$py" -Bu "$src/alternate.py" --grids 2 --stages local full
    "$py" -Bu "$src/alternate.py" --grids 5 --stages local full dg fd
    for l in 6 7;do
        "$py" -Bu "$src/alternate.py" --grids "$l" --stages local full dg
    done
fi
if [ "$mode" != summary ];then
    "$py" -Bu "$src/verification.py" --dest "$dest"
    "$py" -Bu "$src/identity.py" --dest "$dest"
    exec "$py" -Bu "$src/audit.py" --dest "$dest" --complete --fields
fi
exec "$py" -Bu "$src/audit.py" --dest "$dest" --complete
