"""Port-space calculations. All full-wave anchors live in the parent RWG solver."""
from pathlib import Path
import os,sys,itertools,json,time
HERE=Path(__file__).resolve().parent
TOP=HERE.parent
sys.path.insert(0,str(TOP))
from model import model,d,np,la
import hardware as hw
from scipy.special import ndtr
from scipy.optimize import minimize
OUT=HERE/'data'
FIG=HERE/'figures'
for p in [OUT,FIG]:p.mkdir(exist_ok=True)
SIG=float(hw.SIG)
K=20
FS=tuple(hw.FS)
P=512
ALL=np.array(list(itertools.product(range(3),repeat=8)),dtype=int)
N=len(ALL)
A=np.array(d.active)
B=np.array(d.hidden)
a,b=np.triu_indices(4)
e,f=np.triu_indices(12)
THR=1e-12
def pack(y):
    return y[...,a,b]
def real(y):
    return np.concatenate((y.real,y.imag),axis=0)
def op(i):
    """G_z: changes in the 78 independent entries of Z to upper-triangular waves."""
    v=i.transpose(0,2,1)
    raw=(v[:,a,:][:,:,e]*v[:,b,:][:,:,f]+v[:,a,:][:,:,f]*v[:,b,:][:,:,e])
    raw[:,:,e==f]*=.5
    return raw*.5
def loads(codes,fr=3.,route=0,name='S1'):
    return hw.states(fr,codes,route=route)
def scan(z,codes,fr=3.,route=0,name='S1'):
    s,i=hw.drive(z,*loads(codes,fr,route,name))
    return pack(s)*hw.gain(name)**2,i*hw.gain(name)
def ss(x,rcond=THR):
    a,s,v=la.svd(x,full_matrices=False,check_finite=False)
    rank=int(np.sum(s>s[0]*rcond))
    return a[:,:rank],s,v[:rank].T
def outcsv(name,rows):
    d.table(OUT/(name+'.csv'),rows)
def binary(pair,n=8):
    return np.array(list(itertools.product(pair,repeat=n)))
def peak(mat):
    return np.linalg.svd(mat,compute_uv=False)[...,0]
def code(idx):
    return ''.join(str(int(a)) for a in ALL[idx%N])
def write_cost(start,name):
    r=d.runtime(start)
    d.dump(OUT/(name+'_cost.json'),r)
    print(name,r,flush=True)
def sector(pos):
    # The eight fixed centres and the radius come from FREEZE_ZH, independent of images.
    xyz,h=d.grid(8)
    sub=np.linspace(-3,3,7)*h/7
    return 1.5*sum((la.norm(xyz-pos+u,axis=1)<=.036).astype(float)
                   for u in itertools.product(sub,repeat=3))/343
def sectors():
    return np.stack([sector(np.asarray(p)) for p in itertools.product([-.075,.075],repeat=3)])
