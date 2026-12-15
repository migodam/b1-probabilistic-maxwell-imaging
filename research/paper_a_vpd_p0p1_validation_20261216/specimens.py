"""Acquisition only. No material or surrogate is imported by the online driver."""
from pathlib import Path
import sys,json
from types import FunctionType, SimpleNamespace
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'source'))
import objects3 as obj
SEED={'Y':621216100,'H':621216200,'E':621216300}
def edges(mm):
    """True dimensions, in units of 100 mm; every size has the same error direction."""
    return np.array([1.,1.075,.95])+mm/100*np.random.default_rng(621216991).uniform(-1,1,3)
def phases(deg):
    return np.deg2rad(deg*np.random.default_rng(621216992).uniform(-1,1,18))
def recipe(group,i):
    assert 1<=i<=6
    seed=SEED[group]+i
    pseudo=SimpleNamespace(Generator=np.random.Generator,PCG64=lambda _:np.random.PCG64(seed))
    proxy=SimpleNamespace(**{**vars(np),'random':pseudo})
    meta=FunctionType(obj.metadata.__code__,{**vars(obj),'np':proxy})
    m=meta([1,3,2,4,1,3][i-1])
    m.pop('cohort')
    m.update(index=i,seed=seed,peak=[9,12,9,12,12,9][i-1],group=group,generator='Inv_SLAM / Paper A P0 and P1')
    m['texture_phase']=np.random.default_rng(seed+300000000).uniform(-np.pi,np.pi,3).tolist()
    return m
def value(x,y,z,spec):
    v=obj._value(x,y,z,spec)
    if spec['family']=='eccentric':return v
    a,b,c=spec['texture_phase']
    h=np.sin(2*np.pi*x+a)*.46+np.cos(2*np.pi*y+b)*.34+np.sin(2*np.pi*z+c)*.20
    return v*np.minimum(1.,.86+.26*h)
def material(group,i):
    spec=recipe(group,i)
    make=FunctionType(obj.make.__code__,{**vars(obj),'metadata':lambda _:spec,'_value':value},argdefs=obj.make.__defaults__)
    return make(i,16,samples=5)
if __name__=='__main__':
    for group in sys.argv[1:]:
        for i in range(1,7):
            g=group+str(i).zfill(2)
            path=D/'data/offline'/(g+'.npz')
            if not path.exists():np.savez_compressed(path,x=material(group,i),meta=json.dumps(recipe(group,i)))
