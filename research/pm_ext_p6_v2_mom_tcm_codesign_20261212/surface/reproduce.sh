#!/usr/bin/env bash
# Fresh run: bash reproduce.sh /absolute/path/to/new/output_directory
# Check published records: bash reproduce.sh --verify
# Reuse the archived acquisition: bash reproduce.sh --reuse /absolute/new/output
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
py=${PYTHON:-"$here/../../../Gaussian/.venv_nn/bin/python"}
if ! command -v "$py" >/dev/null; then py=python3; fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" == --verify ]]; then
    export P6_SURFACE_OUT="${2:-"$here"}"
    "$py" "$here"/verify.py
    exit
fi
reuse=0
if [[ "${1:-}" == --reuse ]]; then reuse=1; shift; fi
export P6_SURFACE_OUT="${1:-"$here/replay"}"
if [[ -e "$P6_SURFACE_OUT" ]]; then
    printf 'Please supply a new output directory. Existing data are retained.\n' >&2
    exit 1
fi
"$py" "$here"/qualify.py
if [[ "$reuse" == 1 ]]; then
    for part in legal offline; do
        cp "$here/$part"/*.npz "$P6_SURFACE_OUT/$part/"
    done
    cp "$here/data/observations.csv" "$here/data/acquisition.json" "$P6_SURFACE_OUT/data/"
else
    "$py" "$here"/generate.py
fi
for arm in S4 S6 V12 V16; do
    "$py" "$here"/fit.py "$arm"
done
for task in score cross diagnose strip feed figures verify; do
    "$py" "$here"/"$task".py
done
