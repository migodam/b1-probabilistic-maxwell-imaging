"""Common operators imported from the C0 study, redirected before any file output."""
from pathlib import Path
import sys,os
BASE=Path(__file__).resolve().parent
PROJECT=BASE.parents[2]
OUTPUT=Path(os.getenv('PM_RESPONSE_OUT',PROJECT/'.artifacts'/BASE.parent.name/BASE.name))
DEV_DIR=Path(os.getenv('PM_RESPONSE_DEV',PROJECT/'.artifacts'/BASE.parent.name/'cavity_refine'/'independent'))
os.environ['P5R_OUT']=str(OUTPUT)
REFINE=BASE.parent/'cavity_refine'
sys.path.insert(0,str(REFINE))
import common
common.HERE=BASE
common.OUT=OUTPUT
from reconstruct import *
from formal import load_one
from design import HOLDOUT_SIGMA
import platform,resource
sys.path.insert(0,str(BASE))
COST_LIMIT=210.
PENALTY=8.
THRESHOLD=.35
PRESET={
    'F':(None,1.),'H':(None,.25),
    'M8':(8.,1.),'M64':(64.,1.),
    'V8':(8.,.25),'V64':(64.,.25)}
DEV_IDS=tuple(f'{pre}_{i:02}' for pre in ('dev','fresh') for i in range(4))
def read_npz(path,keys=None):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in (f.files if keys is None else keys)}
def csv_rows(name):
    with (BASE/name).open() as f:return list(csv.DictReader(f))
def spec():
    s=read_json(BASE/'LOCK.json')
    assert s['condition']==KEY and s['budget']==BUDGET and s['penalty']==PENALTY
    assert s['beta']==0. and s['detail_steps']==3
    return s
