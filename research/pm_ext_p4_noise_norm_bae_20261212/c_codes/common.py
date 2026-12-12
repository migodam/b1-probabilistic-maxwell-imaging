"""Shared paths, immutable experiment factors and observation IDs."""
from pathlib import Path
import json
import csv
import os
import sys
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '1'
sys.dont_write_bytecode = True
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = 'port_maxwell_highres_3d_benchmark_20261211'
DATA = Path(os.environ.get('PM_CODE_PARENT', ROOT/'.artifacts'/STUDY))
RUN = Path(os.environ.get('PM_CODE_RUN', ROOT/'.artifacts'/HERE.parent.name/HERE.name))
sys.path.insert(0, str(ROOT/'research'/STUDY))
from contract import ACTIVE, FIT_FREQS, TARGETS, coded, load_states, write_json, write_npz
from network import upper
METHODS = ('L2','Huber','Student','Lp1','Lp1.25','Lp1.5','BlockT')
MODES = {'parent': (1, 2, 4, 8), 'thermal': (1, 2)}
KINDS = ('jump','stuck')
def ids():
    for mode, steps in MODES.items():
        for name in TARGETS:
            yield name, mode, 'clean', 0
            for kind in KINDS:
                for k in steps:
                    yield name, mode, kind, k
COUNT = len(list(ids()))
def writer(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
