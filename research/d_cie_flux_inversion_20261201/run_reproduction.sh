#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${D_CIE_PYTHON:-python3}"
jobs="${D_CIE_JOBS:-1}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

evaluate() {
    "$python_bin" audit_acquisition.py data
    "$python_bin" verify_online.py
    "$python_bin" score_offline.py --with-born --jobs "$jobs"
}

refinement_score() {
    "$python_bin" verify_online.py --input diagnostics/grid36/train --runs results/grid36 \
        --receipt results/grid36_receipt.json --methods e_cie1_soft d_flux_soft \
        --no-born --expected-observations 8
    "$python_bin" score_offline.py --refined diagnostics/grid36 --online results/grid36 \
        --output results/grid36_evaluation --jobs "$jobs"
}

case "${1:-verify-saved}" in
    verify-saved)
        evaluate
        refinement_score
        "$python_bin" plot_results.py --refined
        ;;
    regenerate)
        "$python_bin" te_acquire.py --convergence
        "$python_bin" invert_online.py --jobs "$jobs"
        born=()
        for id in 001 005 009 013; do
            born+=("data/train/dfi26-${id}__full__n10.npz" "data/train/dfi26-${id}__half__n10.npz")
        done
        "$python_bin" invert_online.py --jobs "$jobs" --init born \
            --methods e_cie1_soft d_pullback_soft d_flux_soft --fit "${born[@]}"
        evaluate
        "$python_bin" replay_pullback.py
        "$python_bin" compatible_flux_audit.py --dimension 2 --dimension 3 --output compatible_flux_audit.json
        "$python_bin" picard_spectrum.py --offline-dir data/offline --output picard_spectrum.json
        "$python_bin" diagnose_cavities.py
        "$python_bin" cavity_wall_tradeoff.py
        "$python_bin" te_replay.py data results/oracle_mismatch.csv
        "$python_bin" te_replay.py data diagnostics/high_contrast_reference_grid_replay.csv --include-fine \
            --objects 4,8,12,16
        "$python_bin" stage_grid_diagnostic.py data diagnostics/grid36
        "$python_bin" stage_grid_diagnostic.py data diagnostics/grid48 --n 48 --oracle-only
        "$python_bin" invert_online.py --jobs "$jobs" --wall 75 --output results/grid36 \
            --methods e_cie1_soft d_flux_soft --fit diagnostics/grid36/train/*.npz
        refinement_score
        "$python_bin" plot_results.py --refined
        "$python_bin" register_study.py
        ;;
    *)
        echo "Use verify-saved or regenerate." >&2
        exit 2
        ;;
esac
