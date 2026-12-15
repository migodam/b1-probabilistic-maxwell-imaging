#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
P="$PWD"; R=$(cd ../.. && pwd)
K=paper_b_observability_p0p1_validation_20261216
export PB_BASE_DATA="${PB_BASE_DATA:-$R/.artifacts/$K}"
export PB_EM_STORE="$PB_BASE_DATA/em" PB_ABSOLUTE="${PB_ABSOLUTE:-$R/.artifacts/${P##*/}}"
export PYTHON="${PYTHON:-python3}" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$P:$R/research/$K:$R/research/$K/em:$PB_EM_STORE/lib:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mode=${1:-verify}
if [[ $mode == fresh ]]; then
    export PB_ABSOLUTE="$PB_ABSOLUTE/rebuilt"
fi
export PAPER_B_WORK="$PB_ABSOLUTE" FEM_OUT="$PB_ABSOLUTE/fem" PAPER_B_TABLES="$P/data" PAPER_B_FIG="$P/figures"
mkdir -p "$PB_ABSOLUTE/logs"
execute(){ echo "$(date '+%H-%M-%S')  $*"; "$PYTHON" -Bu "$@"; }
if [[ $mode == verify ]]; then execute verify_study.py; exit; fi
if [[ $mode == fresh ]]; then
    execute integral.py 2 origin foil mesh10 mesh6 foil10 foil18 mesh12
    execute volume_control.py
    bash fem/reproduce_fem.sh fresh
    execute motion_ie.py
    execute roi.py 6
    execute quadratic.py 7 6
    execute bridge.py local 2 2r 5
    execute modes.py
    execute dispersion.py
elif [[ $mode != tables ]]; then
    echo 'Use verify, tables or fresh.' >&2; exit 2
fi
execute compare.py D4 D5 D6 D7 A2 A5 A6 A7 V16 VM16 P6 P7
execute channels.py
execute wall.py
execute hull.py D2 D2r D3 D4 D5 D6 D7 F2 F2r F3 W2 W2r W3 A2 A5 A6 A7 P6 P7
execute balance.py A2 A5 A5+A6 A5+A7 A5+D5 A5+D6 A5+D7 A6 A6+A7 A6+D6 A7 A7+D7 C2 C2r C2r+A5 C3 D2 D2r D3 D4 D5 D5+D6 D6 D6+D7 D7 F2r L2r L4 Match Match+D5 Match+D6 Match+D7 Mgap Mgap+F2r RWG RWG+A5 RWG+A5+A6 RWG+A6 RWG+A6+A7 RWG+A7 RWG+C2r RWG+C3 RWG+D5 RWG+D6 RWG+D7 RWG+Match Strip18 Wall12 P6 P7 RWG+P7 RWG+P6 A7+P7 P6+P7 A6+P6 RWG+P6+P7
execute common_codes.py
execute bounded.py
execute certify.py RWG A5 A6 A7 C2 C2r C3 D6 D7 F2r Match Mgap Wall12 P6 P7
execute verify_study.py
execute ledger.py
if [[ ${PB_NUMERIC_ONLY:-0} == 1 ]]; then exit; fi
execute figures.py
execute render.py
