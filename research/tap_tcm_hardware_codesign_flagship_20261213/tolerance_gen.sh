set -euo pipefail
for env in tol100 fine coarse tol50; do
    for arm in S1 S2;do
        "$PY" -u acquire.py "$arm" "$env" new
    done
done
