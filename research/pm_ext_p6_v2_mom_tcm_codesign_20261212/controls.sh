set -eu
py="${PY:-python3}"
"$py" - <<'PY'
from experiment import *
dump(DATA/'candidates_S.json',{k:dict(read('B')[k],fs=[3.]) for k in ['baseline','fin','original']})
PY
for group in "A baseline normal" "S baseline fin original"; do
    "$py" experiment.py $group
    "$py" score.py $group
done
"$py" experiment.py B baseline fin --reg .5 2
for r in 0.5 2; do "$py" score.py B baseline fin --tag "n5_r${r}_l60_main"; done
