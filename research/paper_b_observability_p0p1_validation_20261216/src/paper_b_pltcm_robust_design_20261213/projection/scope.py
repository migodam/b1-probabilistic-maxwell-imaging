"""Parent source is read-only. The compiler writes only into P6_SCR."""
from pathlib import Path
import os, sys, shutil, importlib.util, json
HERE = Path(__file__).resolve().parent
P = HERE.parents[1]/'tap_tcm_hardware_codesign_flagship_20261213'
SCR = Path(os.environ.get('P6_SCR', HERE.parents[2]/'.artifacts'/HERE.parent.name/'projection')).resolve()
DATA = Path(os.environ.get('PROJ_OUT', HERE/'data')).resolve()
os.environ['P6_SCR']=str(SCR)
for p in (SCR,DATA):
    p.mkdir(exist_ok=True, parents=True)
for name in ('rwg.py','rwg_kernel.cpp'):
    src=P/'kernel'/name
    sub=SCR/name
    if not sub.exists() or src.stat().st_mtime_ns>sub.stat().st_mtime_ns:
        shutil.copy2(src,sub)
spec=importlib.util.spec_from_file_location('rwg', SCR/'rwg.py')
rwg=importlib.util.module_from_spec(spec)
sys.modules['rwg']=rwg
spec.loader.exec_module(rwg)
sys.path.insert(0, str(P))
import design as d, hardware as h, model, invert as inv, instrument as ins
import numpy as np
from scipy import linalg as la
ARMS=('S1','S2')
ENVS=('main','tol100')
METHODS=('E','H','S','A')
def geom(arm):
    return json.loads((d.DATA/'geometry.json').read_text())[arm]
def fitpath(arm,env,method,j,long=False):
    sub='extended' if long else 'fits'
    return DATA/sub/f'{arm}_{env}_{method}_{j+1:02d}.npz'
def read_y(arm,env):
    with np.load(ins.runpath(arm,env,'new')) as f:
        return {'y':f['y']}
def prefix(arm,f):
    return SCR/f'{arm}_{round(1000*f)}'
