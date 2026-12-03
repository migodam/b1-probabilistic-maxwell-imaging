#!/bin/bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: %s ABSOLUTE_ARCHIVE.zip ABSOLUTE_PYTHON\n' "$0" >&2
    exit 2
fi
archive_zip=$1
python=$2
root=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$root/archive" "$root/replay/experiments"
unzip -nq "$archive_zip" -d "$root/archive"
(
    cd "$root/archive"
    shasum -a 256 -c SHA256SUMS.txt
) > "$root/archive_verification.log"
cp "$root/archive/experiments/"*.py "$root/replay/experiments/"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
cd "$root/replay/experiments"
for name in kill_tests grid_refinement lifting_checks run_reference_solver; do
    /usr/bin/time -p "$python" "$name.py" > "../$name.log" 2> "../$name.time"
done
/usr/bin/time -p "$python" "$root/audit_phase0.py" | tee "$root/replay/audit.log"
