"""Discovery of original physics and legal, coded-only inputs for P1 v2."""
from pathlib import Path
import json
import os
import sys

for var in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V2 = HERE.parent.name
OUT = ROOT / '.artifacts' / V2 / 'highres'
STUDY = 'port_maxwell_highres_3d_benchmark_20261211'
HIGH = 'pm_ext_p2_v2_highcontrast_fixedpoint_20261212'
NORMAL_DATA = ROOT / '.artifacts' / STUDY
HIGH_DATA = ROOT / '.artifacts' / HIGH / 'acquisition'
sys.path[:0] = [str(HERE), str(ROOT / 'research' / STUDY), str(HERE.parent)]
from contract import TARGETS, write_json, write_npz

BUDGETS = {'short': 48., 'long': 300., 'full': float('inf')}
NORMAL = [(name, snr) for snr in (70, 80) for name in TARGETS]
STRONG = [(f'{family}_e{peak:02}', 70)
          for family in ('shell', 'hollow', 'gap') for peak in (6, 9)]
TRAIN = OUT / 'legal'
RESULT = OUT / 'predictions'
RECEIPT = OUT / 'sealed_predictions.json'


def read_json(path):
    return json.loads(path.read_text())


def package():
    return read_json(TRAIN / 'manifest.json')


def applicable(methods,initial):
    return [m for m in methods if m!='actroot' or initial==.025]


def prediction(case, method):
    return RESULT / f'{case}_{method}.npz'
