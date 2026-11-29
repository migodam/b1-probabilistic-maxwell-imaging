#!/usr/bin/env bash
set -euo pipefail
track_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
study_root="$(cd -- "$track_dir/../../.." && pwd)"
ref_commit=d8241668e3e284a6759bbdbf556408080523f720
ref_git_dir="${1:-$study_root/research/delegated/hc_cie_r2_worktree}"
bundle="${HC_CIE_TRACK2_SOURCE_BUNDLE:-$study_root/.artifacts/hc_cie_20261129/input/HC_CIE_reproducible_bundle_20261129.zip}"
staged="$track_dir/inputs/reference"
mkdir -p "$staged" "$track_dir/results" "$track_dir/figures"
unzip -qn "$bundle" -d "$track_dir/inputs"
git -C "$ref_git_dir" archive "$ref_commit" \
    research/research_max_struct_r2/src \
    research/research_max_struct_r4/src \
    research/research_max_struct_r6/src \
    research/research_max_struct_r8/src \
    research/research_fbg_r3_experiments/src \
    research/research_z_alg_r4_diversity/src \
    research/srap_cie_array_study_20261121/legacy_la.py | tar -x -C "$staged"
