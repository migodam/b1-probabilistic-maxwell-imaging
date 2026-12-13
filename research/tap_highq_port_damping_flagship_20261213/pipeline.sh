#!/usr/bin/env bash
# Run from a new source-only checkout. The supplied archive instead supports "tables" with no new inversion.
set -eu
D=research/tap_highq_port_damping_flagship_20261213
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run_study_step() { python -B -u "$D/$1.py" "${@:2}"; }
case "${1:-tables}" in
    primary) run_study_step campaign capture/primary emit/primary fit/primary fit/hardware fit/ablation audit/primary audit/hardware audit/ablation
             run_study_step replay
             run_study_step campaign fit/reverse audit/reverse ;;
    phase)   run_study_step campaign capture/phase emit/phase fit/phase audit/phase ;;
    cpu)     run_study_step collect; run_study_step directions; run_study_step meshdev
             run_study_step repeat; run_study_step fine20; run_study_step mechanism
             run_study_step dyad_check --csv "$D/evidence/dyad_errors.csv"
             run_study_step dyad_check --contrast --csv "$D/evidence/dyad.csv"
             run_study_step witness/no_load ;;
    dev)     run_study_step capture devcheck; run_study_step develop; run_study_step dev1; run_study_step dev2 ;;
    tables)  run_study_step summarize; run_study_step register; run_study_step figures; run_study_step viewer; run_study_step render ;;
    *) echo "Choose primary, phase, cpu, dev or tables" >&2; exit 2 ;;
esac

