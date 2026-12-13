#!/bin/sh
set -eu
where="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
interpreter="${TMTT_ARRAY_PYTHON:-python3}"
execute() {
    "$interpreter" -B "$where/$1"
}
case "${1:-replay}" in
    rebuild)
        execute prepare_arrays.py
        execute predict_arrays.py
        execute ablate_arrays.py
        ;;
    solve)
        execute predict_arrays.py
        execute ablate_arrays.py
        ;;
    replay) ;;
    *) printf '%s\n' 'Use replay, solve or rebuild' >&2;exit 2 ;;
esac
execute score_arrays.py
execute score_ablation.py
execute summarize_arrays.py
execute alias_arrays.py
execute check_arrays.py
execute array_figures.py
