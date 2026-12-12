set -eu
py="${PY:-python3}"
for r in .5 2; do
    "$py" experiment.py E baseline mobile original --limit 150 --reg "$r"
    if [ "$r" = .5 ];then r=0.5;fi
    "$py" score.py E baseline mobile original --tag "n5_r${r}_l150_main"
done
