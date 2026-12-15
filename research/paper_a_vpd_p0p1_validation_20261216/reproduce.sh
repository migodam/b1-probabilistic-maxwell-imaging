#!/usr/bin/env bash
# Offline scoring or a new acquisition in a fresh directory. Do not overwrite the recorded run.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
py="${PYTHON:-python3}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-verify}" == verify ]]; then
  cd "$here"
  exec "$py" verify_saved.py
fi
if [[ "${1:-}" != all && "${1:-}" != refit ]] || [[ $# != 2 ]]; then
  echo "Use reproduce.sh verify, reproduce.sh all NEW_FOLDER or reproduce.sh refit NEW_FOLDER" >&2
  exit 2
fi
out="$2"
mkdir "$out"
out="$(cd "$out" && pwd -P)"
cp "$here"/*.py "$here"/{FREEZE_ZH.md,SUPPLEMENT_ZH.md,ATTRIBUTION_ZH.md,volume.in,reproduce.sh} "$out/"
cp -R "$here/source" "$out/"
cd "$out"
mkdir -p tables figures data/{train,offline,fit,replay,ideal,yee,strip,walls}
tags=(yee y60 long twin ideal phase1 phase2 phase5 edge02 edge05 cu surf300 strip combo yie)
if [[ "$1" == all ]]; then
  "$py" yee_forward.py develop
  "$py" yee_forward.py verify
  "$py" yee_forward.py refine
  "$py" specimens.py Y H E
  "$py" -u yee_forward.py cases | tee data/yee/kernel.log
  "$py" yee_forward.py evaluate
  "$py" ideal.py long twin ideal edge02 edge05 yie
  "$py" walls.py verify loaded generate
  "$py" strip.py preliminary --work strip_tmp
  cp strip_tmp/strip_preliminary_replay.csv tables/strip_preliminary.csv
  for what in setup subdivision check strip combo summary; do "$py" strip.py "$what" --work strip_tmp; done
  "$py" packet.py "${tags[@]}"
else
  # Only training packets are copied before the prediction stage.
  cp "$here"/data/train/*.npz data/train/
fi
for tag in "${tags[@]}"; do
  "$py" -u invert.py "$tag"
  "$py" -u replay.py "$tag"
done
if [[ "$1" == refit ]]; then
  for what in offline ideal yee walls strip; do cp -R "$here/data/$what/." "data/$what/"; done
  cp "$here"/tables/{strip_*,wall_*,yee_cases_*,yee_dev_*,yee_stencil_*}.csv tables/
  "$py" yee_forward.py evaluate
fi
"$py" score.py
"$py" mechanism.py
"$py" diagnostics.py
"$py" physics.py
"$py" expenses.py
"$py" attribution.py
"$py" planes.py
"$py" accounting.py
"$py" register.py
"$py" artwork.py
"$py" sensitivity.py
"$py" verify_saved.py
