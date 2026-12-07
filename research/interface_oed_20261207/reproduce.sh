#!/bin/sh
set -eu
interface_study=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
interface_root=$(dirname -- "$(dirname -- "$interface_study")")
cd "$interface_root"
interface_results=.artifacts/interface_oed_20261207/reproduction
mkdir -p "$interface_results"
interface_python=${INTERFACE_OED_PY:-python3}
interface_spectrum_python=${INTERFACE_OED_SPECTRUM_PY:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
case "${1:-}" in
  sphere)
    "$interface_python" "$interface_study/sphere_forward.py" --out "$interface_results/sphere_forward.json"
    ;;
  te)
    "$interface_python" "$interface_study/te_cut_moments.py" --order 2 3
    "$interface_python" "$interface_study/te_flux_bubbles.py"
    "$interface_python" "$interface_study/te_shared_fitted.py"
    "$interface_python" "$interface_study/te_plot.py"
    ;;
  oed)
    "$interface_spectrum_python" "$interface_study/oed.py" --output "$interface_results/oed"
    ;;
  replay)
    mkdir -p "$interface_results/oed_replay"
    cp "$interface_study"/oed_grid*_tangents.npz "$interface_study/oed_design.json" "$interface_results/oed_replay/"
    "$interface_spectrum_python" "$interface_study/oed.py" --replay --output "$interface_results/oed_replay"
    ;;
  *)
    printf 'Usage: %s sphere|te|oed|replay\n' "$0" >&2
    exit 2
    ;;
esac
