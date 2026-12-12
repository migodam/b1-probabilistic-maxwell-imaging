"""Constants and comparison manifest. No private inputs here."""
from pathlib import Path
import os, sys
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / 'port_maxwell_highres_3d_benchmark_20261211'
sys.path.insert(0, str(PARENT))
from contract import (TARGETS, FIT_FREQS, UPPER, ACTIVE_UPPER, load_states, coded,
                      write_npz, write_json, acquisition_times)
RUN = Path(os.environ.get('P7_RUN', ROOT / '.artifacts' / HERE.name)).resolve()
SOURCE = Path(os.environ.get('P7_PARENT', ROOT / '.artifacts' / PARENT.name)).resolve()
EV = HERE / 'evidence'
SNRS = (70,80)
SLOTS = ((24,48),(12,24),(16,32),(12,48),(16,48))
MAIN = ('random','empty','cl','oracle')
POOL = np.array(list(dict.fromkeys(map(tuple,np.random.default_rng(712121).integers(0,3,(600,12)))))[:544])
SLOT = 2.
def stem(target,snr,arm,k,t):
    return f'{target}_{snr}_{arm}_k{k}_t{t}'
def manifest():
    for k,t in SLOTS:
        arms=MAIN + (('archive','empty_pad','roi') if k==24 else ())
        for i,name in enumerate(TARGETS):
            for j,snr in enumerate(SNRS):
                offset=(i+j)%len(arms)
                for a in arms[offset:]+arms[:offset]:
                    yield name,snr,a,k,t
def budget(snr,k,t,arm):
    reserved = (k-8)//4 * SLOT if arm in ('cl','roi','empty_pad') else 0.
    overhead = 4*(1.032 + .012*k)
    dwell = (t-reserved-overhead)/(16*k)
    sigma = 10.**(-snr/20)/np.sqrt(2)*np.sqrt(.10/dwell)
    assert dwell>0
    return dict(hold_s=reserved, overhead_s=overhead, dwell_s=dwell, sigma=sigma)
