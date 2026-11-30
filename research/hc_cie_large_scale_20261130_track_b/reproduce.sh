#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
trackb_python="${TRACK_B_PYTHON:-python3}"
trackb_workers="${TRACK_B_WORKERS:-4}"
trackb_mode="${1:-replay}"

case "$trackb_mode" in
  replay)
    "$trackb_python" -B -u generate.py --part all --workers "$trackb_workers"
    "$trackb_python" -B -u batch.py --phase confirmation --config FROZEN.json \
      --output results/replay --workers "$trackb_workers"
    "$trackb_python" -B -u score.py results/replay results/replay_metrics.csv --workers "$trackb_workers"
    "$trackb_python" -B analyze.py --csv results/replay_metrics.csv --runs results/replay \
      --output results/replay_analysis --figures figures/replay
    ;;
  score)
    "$trackb_python" -B -u score.py results/confirmation results/metrics.csv --workers "$trackb_workers"
    "$trackb_python" -B analyze.py --csv results/metrics.csv --runs results/confirmation
    ;;
  figures)
    "$trackb_python" -B analyze.py --csv results/metrics.csv --runs results/confirmation
    ;;
  *)
    printf 'Usage: %s [replay|score|figures]\n' "$0" >&2
    exit 2
    ;;
esac
