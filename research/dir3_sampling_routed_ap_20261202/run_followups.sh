#!/bin/sh
# Run independently paid secondary experiments, then open the scoring partitions.
set -eu

dir3_python=${1:-python3}
dir3_home=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
dir3_data=${2:-"$dir3_home/data"}
dir3_results=${3:-"$dir3_home/results"}
dir3_manifest="$dir3_data/manifest.json"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1

if ! test -d "$dir3_results/main"; then
  echo "Finish the ten-arm main matrix before starting secondary experiments." >&2
  exit 2
fi

"$dir3_python" - "$dir3_manifest" "$dir3_results/main" <<'PY'
import json
from pathlib import Path
import sys

manifest, sealed = map(Path, sys.argv[1:])
armed = ('soft_cie', 'hard_cie', 'nie', 'som', 'dbim', 'air_pr_reset', 'init_pr_reset',
         'init_no_ap', 'air_ap', 'init_ap')
for view in json.loads(manifest.read_text())['observations']:
    for arm in armed:
        base = sealed / view['observation_id'] / arm
        if not base.with_suffix('.json').is_file() or not base.with_suffix('.npz').is_file():
            raise SystemExit(f'Finish sealing {base} before the secondary and independent runs.')
        if json.loads(base.with_suffix('.json').read_text())['status'] != 'sealed':
            raise SystemExit(f'The main run still has a solver exception at {base}.')
PY

"$dir3_python" "$dir3_home/evidence_snapshot.py" --manifest "$dir3_manifest" --results "$dir3_results" --trigger-only

"$dir3_python" "$dir3_home/run_campaign.py" --data-root "$dir3_data" --manifest "$dir3_manifest" \
  --subset route_control --arms air_ap,air_ap_control --out "$dir3_results/route_control" --workers 5 \
  > "$dir3_results/route_control.log" 2>&1

"$dir3_python" "$dir3_home/run_campaign.py" --data-root "$dir3_data" --manifest "$dir3_manifest" \
  --subset closed_shell --synthetic-seconds 30 --out "$dir3_results/shell30" --workers 2 \
  > "$dir3_results/shell30.log" 2>&1

if "$dir3_python" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["trigger"])' \
    "$dir3_results/native_timing_trigger.json"; then
  "$dir3_python" "$dir3_home/run_campaign.py" --data-root "$dir3_data" --manifest "$dir3_manifest" \
    --subset fresnel_native --measured-seconds 36 --out "$dir3_results/native36" --workers 5 \
    > "$dir3_results/native36.log" 2>&1
fi

"$dir3_python" "$dir3_home/run_correction.py" --data "$dir3_data" --manifest "$dir3_manifest" \
  --sealed "$dir3_results/main" --out "$dir3_results/corrected" --workers 5 \
  > "$dir3_results/corrected.log" 2>&1

verification_status=0
score() {
  dir3_folder=$1
  dir3_audit=$2
  shift 2
  "$dir3_python" "$dir3_home/score_campaign.py" --data-root "$dir3_data" --manifest "$dir3_manifest" \
    --sealed "$dir3_results/$dir3_folder" --out "$dir3_results/$dir3_audit" "$@" \
    > "$dir3_results/$dir3_audit.log" 2>&1 || verification_status=1
}

if test "${DIR3_MAIN_REPLAY_ALREADY_COMPLETE:-0}" = 1 && "$dir3_python" - "$dir3_results/audit/independent_replay.json" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
if not path.is_file():
    sys.exit(1)
receipt = json.loads(path.read_text())
incomplete = (receipt['scored'] != 10 * receipt['observations'] or receipt['arm_flags'] or receipt['cases_failed'])
sys.exit(int(bool(incomplete)))
PY
then
  echo "Reusing the independently checked full main matrix."
else
  score main audit --workers 5
fi
score route_control route_control_audit --workers 5 --subset route_control --arms air_ap,air_ap_control
score shell30 shell30_audit --workers 2 --subset closed_shell
if test -d "$dir3_results/native36"; then
  score native36 native36_audit --workers 5 --subset fresnel_native
fi
score corrected correction_audit --workers 5

"$dir3_python" "$dir3_home/route_return_audit.py" --data-root "$dir3_data" --manifest "$dir3_manifest" \
  --receipt-root "$dir3_results/main" --out "$dir3_results/route_return_audit.json" --workers 5 \
  > "$dir3_results/route_return.log" 2>&1

exit "$verification_status"
