#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD"
py="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x ../../Gaussian/.venv_nn/bin/python ]];then py=../../Gaussian/.venv_nn/bin/python;fi
export PYTHON="$("$py" -c 'import sys;print(sys.executable)')"
export PY="$PYTHON" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export P6_SCR="${P6_SCR:-$base/../../.artifacts/$(basename "$base")}"
mkdir -p "$P6_SCR"
export P6_SCR="$(cd "$P6_SCR" && pwd)" MPLCONFIGDIR="$P6_SCR/mpl"
mode="${1:---verify}"
case "$mode" in
--arrays) "$PY" verify.py --arrays;exit;;
--verify)
 "$PY" verify.py
 bash modal/reproduce.sh --verify
 bash ceilings/reproduce.sh --verify
 bash surface/reproduce.sh --verify
 exit;;
--main|--full|--figures|--redesign) ;;
*) echo 'Options: --arrays | --verify | --main | --full | --redesign | --figures';exit 2;;
esac
target="${2:-$P6_SCR/replay-$(date +%Y%m%d-%H%M%S)}"
if [[ -e "$target" ]]; then echo 'Choose a new output directory';exit 1; fi
mkdir -p "$target"; target=$(cd "$target" && pwd)
echo "Replay at $target"
# Keep the shipped arrays and original timings intact. Regenerate in an isolated copy.
tar -cf - --exclude='__pycache__' --exclude='.DS_Store' --exclude='.venv' --exclude='ORIGINAL_REQUEST.md' . | (cd "$target" && tar -xf -)
cd "$target"
export P6_SCR="$target/.scratch"
mkdir -p "$P6_SCR"
plot(){
 "$PY" drawings.py
 "$PY" figures.py
 "$PY" atlas.py
 "$PY" viewer.py
}
if [[ "$mode" == --figures ]];then plot;exit;fi
if [[ "$mode" == --redesign ]];then
 mv data/calibration reference_calibration
 for s in screen refine choose stage codesign split; do "$PY" "$s.py"; done
 "$PY" drawings.py
 "$PY" -c "import audit;print(audit.verify())"
 exit
fi
# Primary replay starts with saved noisy legal arrays. Raw primary estimates are recomputed for both batches.
if [[ "$mode" == --main ]];then
 mkdir -p reference
 for c in new confirm; do
    for arm in S1 S2 S3 VV;do
      mv "data/fits/${arm}_main_${c}_primary_empty" reference/
      "$PY" invert.py "$arm" main "$c" primary empty 48
    done
 done
 "$PY" score.py all
 "$PY" - <<'PY'
from pathlib import Path
import numpy as np
for p in sorted(Path('reference').glob('*/??.npz')):
    a=np.load(p);b=np.load('data/fits/'+p.parent.name+'/'+p.name)
    print(p,'relative estimate delta',np.linalg.norm(a['x']-b['x'])/np.linalg.norm(a['x']))
PY
 exit
fi
# Full replay holds the selected layout, state sequence, dwells, random seeds and hardware budgets fixed.
mkdir reference
for p in data/{legal,fits,errata,continuation,calibration,offline/waves} shape/data;do mv "$p" reference/;done
mkdir -p data/{legal,fits,calibration} shape/data
mv data/offline/{blind,confirm}.npz reference/
"$PY" specimens.py
"$PY" confirm.py
"$PY" pec_check.py
"$PY" stage.py
for a in S1 S2;do
    "$PY" acquire.py "$a" main new old confirm
    for env in fine coarse tol100 tol50;do "$PY" acquire.py "$a" "$env" new;done
done
"$PY" repro_forward.py
"$PY" pin.py
"$PY" ablate.py
"$PY" lots.py
bash batch.sh S1 S2 S3 VV
for c in old confirm;do
 for a in S1 S2 S3 VV;do
    if [[ "$a" != VV ]];then "$PY" instrument.py "$a" main "$c";fi
    if [[ "$c" == old ]];then "$PY" invert.py "$a" main "$c" initial empty 24;fi
    "$PY" invert.py "$a" main "$c" primary empty 48
 done
done
"$PY" finer.py S1 S2 S3 VV
"$PY" challenge_queue.py tol100 fine coarse tol50
"$PY" challenge.py Q30:known:S1,S2,S3,VV Q80:known:S1,S2,S3,VV pin:known:S1,S2,S3,VV pin:empty:S1,S2,S3,VV split:known:S1,S2,S3,VV
"$PY" uncalibrated.py tol100 fine
"$PY" metrology.py bench survey
"$PY" strong.py
"$PY" extend.py
bash shape/reproduce.sh both "$target/shape/data"
"$PY" score.py all
"$PY" score_shape.py new confirm
"$PY" ledger.py
"$PY" audit.py
"$PY" verify.py
plot
bash modal/reproduce.sh --all
bash ceilings/reproduce.sh --full
bash surface/reproduce.sh "$target/surface-run"

