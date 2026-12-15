#!/bin/sh
# Three completely independent GHz batches can also be launched by acquire_em.py per --frequency.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
py=${C4_PYTHON:-python3}
mode=${1:-replay}
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  one)
    if [ "$#" -eq 0 ]; then set -- fine 4 slot series; fi
    exec "$py" -Bu "$here/acquire_em.py" --one "$@"
    ;;
  regenerate|replay) ;;
  *) echo 'Usage: sh reproduce_em.sh [one [fine 4 slot series] | replay | regenerate]' >&2; exit 2 ;;
esac
export C4_EM_REPORT=${C4_EM_REPORT:-"$here"}
mkdir -p "$C4_EM_REPORT"
if [ "$mode" = regenerate ]; then
    "$py" -Bu "$here/acquire_em.py"
    "$py" -Bu "$here/estimate_em.py"
    "$py" -Bu "$here/check_fields.py"
else
    "$py" -Bu "$here/check_fields.py" --check-only
fi
"$py" -Bu "$here/score_em.py"
"$py" -Bu "$here/summarize_em.py"
"$py" -Bu "$here/figures_em.py"
