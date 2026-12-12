"""Paths and shared data contract. No access to any labels or files on import."""
from pathlib import Path
import os
import sys
import json
import csv
from time import perf_counter, process_time
for var in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var] = '1'
sys.dont_write_bytecode = True
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P4 = ROOT/'research'/'pm_ext_p4_noise_norm_bae_20261212'/'c_codes'
OLD = Path(os.environ.get('PM_CODES_V1', ROOT/'.artifacts'/P4.parent.name/P4.name))
OUT = Path(os.environ.get('PM_CODES_V2', ROOT/'.artifacts'/HERE.parent.name/HERE.name))
sys.path.insert(0, str(P4))
from common import ACTIVE, TARGETS, FIT_FREQS, METHODS, coded, load_states, upper, writer, write_npz, write_json
from contract import UPPER
from invert import lm, matrix, weights
from stages import _canonical
N = 36
