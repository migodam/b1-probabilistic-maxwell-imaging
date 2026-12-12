set -eu
py="${PY:-python3}"
for g in 'A baseline normal' 'S baseline fin' ; do
    "$py" experiment.py $g --limit 150
    "$py" score.py $g --tag n5_r1_l150_main
done
"$py" experiment.py C joint --reg 0.5 2
for r in 0.5 2;do "$py" score.py C baseline joint --tag n5_r${r}_l60_main;done
for r in 0.5 1 2; do
  "$py" experiment.py B baseline fin kite original --reg $r --limit 150
  "$py" experiment.py C joint --reg $r --limit 150
  "$py" score.py B baseline fin kite original --tag n5_r${r}_l150_main
  "$py" score.py C baseline original joint --tag n5_r${r}_l150_main
done
