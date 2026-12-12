#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cd "$root"
study=$(basename "$here")
run="$root/.artifacts/$study"
mode=${1:-replay}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PM_CODES_V1 PM_CODES_V2 PM_CODE_PARENT PM_CODE_RUN PM_A_RUN PM_V2_FREQ_RUN PM_V2_FREQ_TABLES PM_V2_FIGURES PM_FREQ_RUN B2_OUT B2_RESULTS
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x Gaussian/.venv_nn/bin/python ]]; then PYTHON="$root/Gaussian/.venv_nn/bin/python"; else PYTHON=python3; fi
fi
PYTHON=$(command -v "$PYTHON")
if [[ $PYTHON != /* ]]; then PYTHON="$root/$PYTHON"; fi
export PYTHON
if [[ -n "${PYTHON_FREQ:-}" ]]; then
  PYTHON_FREQ=$(command -v "$PYTHON_FREQ")
  if [[ $PYTHON_FREQ != /* ]]; then PYTHON_FREQ="$root/$PYTHON_FREQ"; fi
  export PYTHON_FREQ
fi
mkdir -p "$run"
export MPLCONFIGDIR="$run/mpl"
case "$mode" in
  full)
    dest="${2:-$root/.artifacts/${study}_fresh}"
    "$PYTHON" "$here/bundle.py" --stage "$dest"
    cd "$dest"
    exec bash "research/$study/reproduce.sh" resume
    ;;
  replay|resume|data|plots|arrays) ;;
  *) echo "Use replay | full [empty destination] | resume | data | plots | arrays" >&2; exit 2 ;;
esac
if [[ $mode = resume || $mode = data ]]; then
    "$PYTHON" "$here/stage.py" a
    "$PYTHON" "$here/stage.py" dev
    if [[ $mode = data ]]; then exit; fi
    "$PYTHON" "$here/a1.py" 12
    "$PYTHON" "$here/a1.py" 16
    "$PYTHON" "$here/spectrum.py" 12 16
    "$PYTHON" "$here/develop.py" 0
    "$PYTHON" "$here/extra.py" 0 3 8
    "$PYTHON" "$here/integrate.py" 12,8 16,8
    "$PYTHON" "$here/engine.py" audit
    "$PYTHON" "$here/image_run.py" 12,0,12,mid,tilt,fine,lift 16,0,12,mid,tilt,fine,lift
    "$PYTHON" "$here/nulls.py" acquire 100 112
    "$PYTHON" "$here/nulls.py" invert 100 112
    if [[ ! -f "$run/codes/sealed.json" ]]; then
        if [[ -f "$run/codes/offline/labels.json" ]]; then op=resume; else op=full; fi
        bash "$here/codes/run.sh" "$op"
    fi
    "$PYTHON" "$here/stage.py" codes
    "$PYTHON" "$here/image_run.py" 0,0,36,mid
    "$PYTHON" "$here/reference.py"
    "$PYTHON" "$here/single.py"
    "$PYTHON" "$here/refine.py" A Z C
    "$PYTHON" "$here/budget.py"
    "$PYTHON" "$here/new_codes.py" acquire
    "$PYTHON" "$here/new_codes.py" fit
    "$PYTHON" "$here/contact_trial.py"
    "$PYTHON" "$here/cli_trial.py"
    "$PYTHON" "$here/fresh.py" acquire
    "$PYTHON" "$here/fresh.py" fit
    if [[ ! -f "$here/b/b_arrays.npz" ]]; then
        bash "$here/b/run_b.sh" full --workers "${B_WORKERS:-1}"
        cp -R "$run/b/replicate/offline/.artifacts/$study/b/results/." "$here/b/"
    fi
    if [[ ! -f "$run/freq/closed.json" ]]; then
        if [[ ! -f "$run/freq/vault/labels.json" ]]; then PYTHON="${PYTHON_FREQ:-$PYTHON}" bash "$here/freq/run.sh" generate; fi
        PYTHON="${PYTHON_FREQ:-$PYTHON}" bash "$here/freq/run.sh" fit
    fi
    if [[ ! -f "$run/freq/broad.npz" ]]; then "${PYTHON_FREQ:-$PYTHON}" "$here/freq/single_check.py" run; fi
fi
if [[ $mode != plots ]]; then
    "$PYTHON" "$here/prior_replay.py"
    "$PYTHON" "$here/assess.py"
    rc=0
    "$PYTHON" "$here/path_score.py" || rc=$?
    if [[ "$rc" -eq 3 && "$mode" == resume ]]; then
        read -ra extra < "$run/more.txt"
        "$PYTHON" "$here/integrate.py" "${extra[@]}"
        "$PYTHON" "$here/path_score.py"
    elif [[ "$rc" != 0 ]]; then exit "$rc"; fi
    "$PYTHON" "$here/controls.py"
    "$PYTHON" "$here/score_images.py"
    "$PYTHON" "$here/score_pass.py"
    "$PYTHON" "$here/joint.py"
    "$PYTHON" "$here/interaction.py"
    "$PYTHON" "$here/score_budget.py"
    "$PYTHON" "$here/readout.py"
    "$PYTHON" "$here/fresh_score.py"
    if [[ "$mode" != arrays ]]; then
        bash "$here/b/run_b.sh" replay
        bash "$here/codes/run.sh" score
        PYTHON="${PYTHON_FREQ:-$PYTHON}" bash "$here/freq/run.sh" score
        if [[ $mode == resume ]]; then "${PYTHON_FREQ:-$PYTHON}" "$here/limits.py" prepare fit; fi
        "$PYTHON" "$here/limits.py" score
    fi
    "$PYTHON" "$here/check.py"
    "$PYTHON" "$here/account.py"
fi
if [[ $mode != arrays ]]; then
    "$PYTHON" "$here/plots.py"
    "$PYTHON" "$here/signals.py"
    "$PYTHON" "$here/extensions.py"
    "$PYTHON" "$here/support.py"
    "$PYTHON" "$here/budget_plot.py"
    "$PYTHON" "$here/viewer.py"
fi
