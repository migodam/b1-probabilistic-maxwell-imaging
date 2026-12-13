set -euo pipefail
for arm in S1 S2 S3 VV; do 
    src=data/fits/${arm}_main_old_primary_empty
    dst=data/fits/${arm}_main_old_initial_empty
    if [[ ! -d "$dst" ]]; then mv "$src" "$dst"; fi
    "$PY" -u invert.py "$arm" main old primary empty 48
done
