#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
study=$(basename "$here")
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x Gaussian/.venv_nn/bin/python ]]; then PYTHON="$root/Gaussian/.venv_nn/bin/python"; else PYTHON=python3; fi
fi
export PYTHON=$(command -v "$PYTHON")
if [[ $PYTHON != /* ]]; then PYTHON="$PWD/$PYTHON"; fi
DEVICE=${DEVICE:-cpu}
unset PM_A_RUN PM_A_RESULTS PM_A_FIGURES PM_B_OUT PM_B_RESULTS PM_CODE_PARENT PM_CODE_RUN PM_FREQ_RUN PM_FREQ_SUMMARY
mode=${1:-replay}
dest=${2:-"$root/.artifacts/${study}_fresh"}
case "$mode" in
  full)
    "$PYTHON" "$here/bundle.py" --stage "$dest"
    cd "$dest"
    export DEVICE
    exec bash "research/$study/reproduce.sh" resume
    ;;
  replay|resume|prior-check) ;;
  *) echo 'Use replay, prior-check, full [new folder] or resume (in a staged folder).' >&2; exit 2 ;;
esac
run="$root/.artifacts/$study"
mkdir -p "$run"
export MPLCONFIGDIR="$run/mpl"
if [[ "$mode" == prior-check ]]; then
    "$PYTHON" "$here/a_checks.py"
    exit
fi
if [[ "$mode" == resume ]]; then
    if [[ ! -f "$run/a/seal.json" ]]; then
        "$PYTHON" "$here/a_prior.py" --device "$DEVICE"
        "$PYTHON" "$here/a_fit.py" --device "$DEVICE" --device12 "${DEVICE12:-$DEVICE}" --device16 "${DEVICE16:-$DEVICE}"
    fi
    "$PYTHON" "$here/a_score.py"
    "$PYTHON" "$here/a_diagnostics.py" --device "${DIAGNOSTIC_DEVICE:-$DEVICE}"
    PM_B_OUT="$run/b" PM_B_RESULTS="$here/b" bash "$here/b/run_b.sh"
    if [[ -f "$run/c_codes/sealed.json" ]]; then cmode=score
    elif [[ -f "$run/c_codes/offline/labels.json" && -f "$run/c_codes/checks.json" ]]; then cmode=resume
    else cmode=full; fi
    bash "$here/c_codes/run.sh" "$cmode"
    if [[ -f "$run/c_freq/stability/closed.json" ]]; then fmode=score
    elif [[ -f "$run/c_freq/closed.json" ]]; then fmode=stability
    else fmode=full; fi
    PYTHON="${PYTHON_FREQ:-$PYTHON}" bash "$here/c_freq/run_all.sh" "$fmode"
else
    "$PYTHON" "$here/a_score.py"
    "$PYTHON" "$here/a_diagnostics.py" --score
    if [[ -f "$run/cuda/audit16.npz" && -f "$run/cuda/audit12.npz" ]]; then
        "$PYTHON" "$here/a_cuda_score.py"
    else
        echo 'No saved T4 check. Use the optional CUDA steps in HANDOFF_ZH.md.'
    fi
    "$PYTHON" "$here/b/b_replay.py"
    "$PYTHON" "$here/b/b_figures.py"
    bash "$here/c_codes/run.sh" score
    PYTHON="${PYTHON_FREQ:-$PYTHON}" bash "$here/c_freq/run_all.sh" score
fi
"$PYTHON" "$here/b/b_information.py"
"$PYTHON" "$here/a_checks.py"
"$PYTHON" "$here/a_figures.py"
"$PYTHON" "$here/viewer.py"
"$PYTHON" "$here/verify_p4.py"
