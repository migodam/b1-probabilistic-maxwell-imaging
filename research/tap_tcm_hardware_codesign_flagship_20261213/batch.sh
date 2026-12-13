set -euo pipefail
for arm in "$@"; do
    if [ "$arm" != VV ];then "$PY" instrument.py "$arm" main new;fi
    "$PY" -u invert.py "$arm" main new primary empty 48
done
for loss in half double square;do
    for arm in "$@";do
        if [ "$arm" != VV ];then "$PY" -u invert.py "$arm" main new "$loss" empty 48;fi
    done
done
