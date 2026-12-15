#!/usr/bin/env bash
# Rebuild in a fresh directory. Invocations are independent of the caller's cwd.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
study="$(dirname "$here")"
repo="$(cd "$study/../.." && pwd)"
art="$repo/.artifacts/$(basename "$study")"
output="$art/$(basename "$here")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run_python() { python -B -u "$here/$1.py" "${@:2}"; }
case "${1:-report}" in
 workspace)
    dest="${2:?provide an unused destination path}"
    if [[ -e "$dest" ]]; then echo 'Choose an unused folder for the replay.' >&2; exit 2; fi
    mkdir -p "$dest/research" "$dest/.artifacts/$(basename "$study")"
    cp -R "$study" "$dest/research/"
    for folder in primary obs_primary phase obs_phase repeat fine20; do
      cp -R "$art/$folder" "$dest/.artifacts/$(basename "$study")/"
    done
    printf 'New script in %s/research/%s/%s/pipeline.sh\n' "$dest" "$(basename "$study")" "$(basename "$here")"
    ;;
 report)
    run_python summarize_new
    run_python alternate
    run_python costs
    run_python extra_tables
    run_python plots
    run_python landscape
    run_python sections
    run_python details
    run_python register_new
    run_python web
    ;;
 balls)
    run_python basin --out "$output/balls"
    run_python polish
    run_python yee
    run_python transfer ;;
 generate)
    run_python acquire --only 6 8
    run_python acquire --cpu
    run_python resolution capture --out "$output/std" ;;
 train)
    for part in primary currents phase bands; do run_python compare "$part"; done
    run_python smallshift fit
    run_python switched fit
    run_python challenge fit
    run_python lower fit
    run_python resolution small --out "$output/std"
    run_python resolution large --out "$output/std" ;;
 score)
    run_python readout primary currents phase bands
    run_python local primary bands
    run_python smallshift score
    run_python switched grade
    run_python challenge score
    run_python lower score
    run_python resolution score --out "$output/std" ;;
 bundle)
    run_python bundle_new ;;
 *) echo 'workspace DEST | balls | generate | train | score | report | bundle' >&2; exit 2 ;;
esac
