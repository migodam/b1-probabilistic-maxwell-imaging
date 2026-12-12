"""Fixed paths, BLAS settings and shared observation names. No DUT netlists."""
import csv
import os
from pathlib import Path
import sys
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = ROOT / 'research' / 'port_maxwell_full_audit_remediation_20261211'
UPSTREAM = ROOT / 'research' / 'port_maxwell_regime3_dispersive_closure_20261209'
BASE = ROOT / '.artifacts' / PARENT.name / 'b_regime3' / 'cases'
OUT = Path(os.environ.get('PM_FREQ_RUN', ROOT / '.artifacts' / HERE.parent.name / HERE.name)).resolve()
SUMMARY = Path(os.environ.get('PM_FREQ_SUMMARY', HERE / 'results')).resolve()
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'mpl'))
sys.path[:0] = [str(UPSTREAM), str(PARENT)]
OBS = [f'b11_n{n}_{kind}__matched_1x' for n in [2,4] for kind in ['notch','pass','unequal']]
SAMPLES = ['clean', 'jump1', 'jump2', 'shift', 'thermal1', 'thermal2', 'thermal3']
METHODS = ['thermal', 'GLS', 'Huber', 'Student', 'p1', 'p1.25', 'p1.5', 'Phase', 'Register']
BANDS = METHODS[:7] + ['curvature_t']
def table(name, rows):
    SUMMARY.mkdir(parents=True, exist_ok=True)
    with (SUMMARY/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=tuple(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
