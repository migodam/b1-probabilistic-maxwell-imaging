"""Paths and common cold-start physical operators. No measurements accessed on import."""
from pathlib import Path
import os,sys
BASE=Path(__file__).resolve().parent
ROOT_DIR=BASE.parents[2]
OUTPUT=Path(os.getenv('PM_CC_OUT',ROOT_DIR/'.artifacts'/BASE.parent.name/BASE.name))
DEV_DIR=Path(os.getenv('PM_CC_DEV',ROOT_DIR/'.artifacts'/BASE.parent.name/'cavity_refine'/'independent'))
os.environ['P5R_OUT']=str(OUTPUT)
REFINE=BASE.parent/'cavity_refine'
sys.path.insert(0,str(REFINE))
import common
common.HERE=BASE
common.OUT=OUTPUT
from reconstruct import *
from formal import load_one
from design import HOLDOUT_SIGMA,HARDWARE_FREQUENCY_HZ
from network import real_rows,passive_indices,upper_jac
from scipy.linalg import solve_triangular,cholesky
import platform,resource
sys.path.insert(0,str(BASE.parent/'cavity_response'))
sys.path.insert(0,str(BASE))
PENALTY=8.
THRESHOLD=.35
DEV_IDS=tuple(f'{pre}_{i:02}' for pre in ('dev','fresh') for i in range(4))
OLD=list(IDS)
NEW=[f'p5cc_3d_{i+1:02}' for i in range(6)]
OBJECTS=OLD+NEW
SEEDS=tuple(range(13847100,13847106))
ND=len(OBJECTS)
def read_npz(path,keys=None):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in (f.files if keys is None else keys)}
def csv_rows(name):
    with (BASE/name).open() as f:return list(csv.DictReader(f))
def spec():
    s=read_json(BASE/'LOCK.json')
    assert s['condition']==KEY and s['budget']==BUDGET and s['ids']==OBJECTS and s['seeds']==list(SEEDS)
    assert s['beta']==0. and s['detail_steps']==3 and s['reserve']==30. and s['threshold']==THRESHOLD
    return s
def group(i):
    return 'replay' if i<6 else 'new'
def sigma():
    return contract()['conditions'][KEY]['thermal_sigma']
