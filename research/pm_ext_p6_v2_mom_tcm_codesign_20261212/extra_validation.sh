set -eu
py="${PY:-python3}"
"$py" experiment.py E combined --reg 0.5 2 --limit 150
"$py" experiment.py E combined --ref 8 --inv 6 --limit 150
