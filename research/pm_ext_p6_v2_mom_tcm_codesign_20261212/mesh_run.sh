set -eu
py="${PY:-python3}"
"$py" experiment.py C baseline joint --ref 8 --inv 6 --limit 110
"$py" score.py C baseline joint --ref 8 --tag n6_r1_l110_main
"$py" experiment.py B fin --ref 8 --inv 6 --limit 110
"$py" score.py B baseline fin --ref 8 --tag n6_r1_l110_main
