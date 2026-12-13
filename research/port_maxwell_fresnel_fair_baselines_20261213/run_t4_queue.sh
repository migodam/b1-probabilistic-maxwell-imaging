#!/usr/bin/env bash
set -euo pipefail

study=research/port_maxwell_fresnel_fair_baselines_20261213
refine=research/port_maxwell_gpu_fresnel_20261207/refine
online=.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed
out=${1:-"$study/evidence/runs"}
logs=${2:-"$study/evidence/logs"}
mkdir -p "$out" "$logs"

for pair in "target-01 cie" "target-03 tsom" "target-01 cg" "target-03 cie" \
            "target-01 tsom" "target-03 cg" "target-01 dbim_direct" "target-01 dbim_continuation"; do
    read -r target method <<< "$pair"
    id="${target}_${method}"
    if [[ ! -f "$out/$target/$method/fit.json" ]]; then
        python -B "$study/run_fair.py" --target "$target" --method "$method" \
            --refine "$refine" --online "$online" --out "$out" > "$logs/${id}_fit.log" 2>&1
    fi
    python -B "$study/audit_fair.py" --target "$target" --method "$method" \
        --refine "$refine" --online "$online" --out "$out" > "$logs/${id}_audit.log" 2>&1
done
