"""Read-only access to Paper B's frozen circuits, geometry and saved EM fields."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'paper_b_observability_p0p1_validation_20261216'
PREV=Path(os.environ.get('PB_BASE_DATA',ROOT.parents[1]/'.artifacts'/OLD.name))
OUT=Path(os.environ.get('PB_ABSOLUTE',ROOT.parents[1]/'.artifacts'/ROOT.name))
os.environ.update(PAPER_B_WORK=str(OUT),PAPER_B_TABLES=str(ROOT/'data'),PAPER_B_FIG=str(ROOT/'figures'),PB_EM_STORE=str(PREV/'em'))
for a in (OLD,OLD/'em',PREV/'em/lib'):sys.path.insert(0,str(a))
from study import *
from spectra import jac,curves,AMP,FOUR
from functools import lru_cache
from itertools import product
ARP=['S1','S2']
def stamp(f):return int(round(f*1000))
def srcpath(tag,n,f):return WORK/'em'/f'{tag}_{n}_{stamp(f)}.npz'
(WORK/'em').mkdir(exist_ok=True)
def load(p):
    with np.load(p,allow_pickle=False) as q:return dict(q)
def prev(n,tag,f,bg):
    return load(PREV/'em'/f'{n}_{tag}_{stamp(f)}_{bg}.npz')
def original(n,f):
    i=FOUR.index(f)
    return np.load(OLD/'locked/reference16.npz')[n][i]
def fmt(f):return f'{f:.2f}'
def rel(x,y):return np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-25)
def errdb(x,y):return 10*np.log10(x/y)
def port(q,kind):
    z=q[kind]
    return z
BASES=['L1','L2','L3','L2p','L2r','L4','C1','C2','C2r','C3']
@lru_cache(18)
def get(tag,n,f):
    if tag in BASES or (WORK/'fem'/f'{n}_{tag}_{stamp(f)}_empty.npz').is_file():
        def q(bg):
            return prev(n,tag,f,bg) if tag in BASES else load(WORK/'fem'/f'{n}_{tag}_{stamp(f)}_{bg}.npz')
        a=q('empty');b=q('sphere')
        y=dict(z=a['z'],z8=b['z'],dz=a['dz'],dz8=b['dz'])
        if 'dg' in a and 'dg' in b:y.update(dg=a['dg'],dg8=b['dg'])
        try:y['z16']=q('sphere16')['z']
        except FileNotFoundError:pass
        return y
    return load(srcpath(tag,n,f))
def has(tag,full=False):
    for n,f in product(ARP,FOUR):
        if tag not in BASES and not srcpath(tag,n,f).is_file() and not (WORK/'fem'/f'{n}_{tag}_{stamp(f)}_sphere.npz').exists():return False
        if full and 'z16' not in get(tag,n,f):return False
    return True
def codes(n,f):
    c,rt,w=plan(n,f);assert np.all(rt==0)
    ix=np.ravel_multi_index(c.T,(3,)*8)
    assert np.array_equal(h.CODES[ix],c)
    return ix,w
CACHE=WORK/'powers';CACHE.mkdir(exist_ok=True)
@lru_cache(128)
def powers(t,n,f):
    path=CACHE/f'{t}_{n}_{stamp(f)}.npy'
    if not path.exists():
        a=get(t,n,f)
        y=np.vstack([h.powers(a['z'],a['z16'],f,c) for c in np.array_split(h.CODES,24)])
        assert np.all(y>0)
        tmp=path.with_suffix('.'+str(os.getpid())+'.npy');np.save(tmp,y);tmp.replace(path)
    return np.load(path)

def record(file,rows):
    rows=list(rows);assert rows
    path=DATA/file;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
