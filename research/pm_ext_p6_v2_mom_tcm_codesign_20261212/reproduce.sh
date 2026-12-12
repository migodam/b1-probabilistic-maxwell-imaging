#!/usr/bin/env bash
# Run at the root of this study. Workflows with computation never replace the sealed arrays.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$here"
py="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x "$here/../../Gaussian/.venv_nn/bin/python" ]]; then py="$here/../../Gaussian/.venv_nn/bin/python";fi
py=$("$py" -c 'import sys;print(sys.executable)')
export PY="$py" PYTHON="$py" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
mode="${1:---verify}"
case "$mode" in
--verify)
    "$py" verify.py
    "$py" diagnosis/run.py check
    if [[ -f modal/data/E_mobile_main_ball_3000.npz ]];then
        (cd modal && "$py" -c "import audit; audit.table=lambda *args:None; audit.verify()")
    else
        echo 'The full per-tone current arrays are included in the Release. The compact checkout checks stacked singular values.'
    fi
    bash surface/reproduce.sh --verify
    exit 0;;
--primary|--full|--redesign) ;;
*) echo "usage: bash reproduce.sh [--verify | --primary | --full | --redesign] [output parent]";exit 2;;
esac
base=${2:-"$here/../../.artifacts/$(basename "$here")"}
mkdir -p "$base";base=$(cd "$base" && pwd)
dest=$(mktemp -d "$base/replay.XXXXXX")
study="$dest/research/$(basename "$here")"
mkdir -p "$study/data" "$study/figures" "$study/kernel/data"
echo "New study directory $study"
export P6_SCR="$dest/.artifacts/$(basename "$here")" MPLCONFIGDIR="$dest/mpl"
cp ./*.py ./*.sh ./*.template "$study/"
cp kernel/*.py kernel/*.cpp "$study/kernel/"
cp kernel/data/codes.npy kernel/data/fixtures.json kernel/data/calibration.json "$study/kernel/data/"
cd "$study"
if [[ "$mode" = --primary ]];then
    cp "$here/data/candidates_E.json" data/
    "$py" - "$here" <<'PY'
from experiment import *
import shutil
old=Path(sys.argv[1])
cfg=read('E');tag='n5_r1_l150_main'
for arm in ['baseline','mobile','original','combined']:
    d=ident('E',arm,6);d.mkdir(parents=True)
    shutil.copyfile(old/d.relative_to(ROOT)/'legal.npz',d/'legal.npz')
    solve(cfg[arm],5,d,tag,1.,150)
# Only after all four sets have been fitted, compare the arrays.
for arm in ['baseline','mobile','original','combined']:
    d=ident('E',arm,6);file=d/(tag+'.npz')
    new=np.load(file);sealed=np.load(old/file.relative_to(ROOT))
    print(arm,{k:float(np.max(abs(new[k]-sealed[k]))) for k in ['x','s','h']})
PY
    exit 0
fi
if [[ "$mode" = --redesign ]];then
    for src in study match alt align diverse orthogonal programmable;do "$py" "$src".py;done
    echo "Design-only run in $study/data"
    exit 0
fi
cp "$here"/data/{candidates_A.json,candidates_B.json,candidates_C.json,candidates_D.json,candidates_E.json,choices.json,predicted_*.csv} data/
cp "$here/kernel/data/"{parents.npz,observations.csv} kernel/data/
mkdir -p diagnosis/parent diagnosis/figures diagnosis/results modal/data modal/figures
cp "$here"/diagnosis/*.py diagnosis/
cp "$here"/diagnosis/parent/*.npz diagnosis/parent/
cp "$here"/modal/*.py "$here"/modal/*.sh modal/
"$py" experiment.py B baseline fin original kite
"$py" score.py B baseline fin original kite
bash controls.sh
"$py" experiment.py C joint reach detail
"$py" score.py C baseline original joint reach detail
bash refine.sh
bash mesh_run.sh
"$py" experiment.py D baseline combined original polar mobile --limit 150
"$py" score.py D baseline combined original polar mobile --tag n5_r1_l150_main
"$py" experiment.py E mobile original combined --limit 150
"$py" score.py E baseline mobile original combined --tag n5_r1_l150_main
bash validate.sh
"$py" experiment.py E baseline mobile original --ref 8 --inv 6 --limit 150
bash extra_validation.sh
"$py" repeat.py
"$py" secondary.py
"$py" boundary.py
"$py" sharp.py --cube
"$py" sharp.py
"$py" prebuild.py
"$py" fine.py
"$py" experiment.py G baseline mobile original combined --level fine --limit 150
"$py" score.py G baseline mobile original combined --tag n5_r1_l150_fine
"$py" transfer.py
"$py" aggregate.py
"$py" paper.py
"$py" robustness.py
"$py" explore.py
"$py" diagnosis/run.py all
bash modal/reproduce.sh all
export P6_KERNEL="$study/kernel" P6_SURFACE_CACHE="$P6_SCR/surface"
bash "$here/surface/reproduce.sh" "$study/surface"
"$py" verify.py --waves
echo "Finished at $study"

