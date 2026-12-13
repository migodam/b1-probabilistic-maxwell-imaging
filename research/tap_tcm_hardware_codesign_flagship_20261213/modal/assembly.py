"""Independent empty RWG/field assembly. No material or observation file is opened."""
import os,sys,json,shutil,tempfile
from pathlib import Path
for key in ('MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import design as d
from design import np,la,rel,rwg
DATA=ROOT/'data'
FIG=ROOT/'figures'
SCR=d.SCR/'modal'
N=8
for path in (DATA,FIG,SCR): path.mkdir(exist_ok=True,parents=True)
def kernel():
    # A private copy avoids writing into the shared parent kernel.
    with tempfile.TemporaryDirectory(dir=SCR) as temp:
        location=rwg.__file__
        try:
            rwg.__file__=str(Path(temp)/'rwg.py')
            shutil.copyfile(ROOT.parent/'kernel/rwg_kernel.cpp',Path(temp)/'rwg_kernel.cpp')
            rwg._lib()
        finally:rwg.__file__=location
def geom(name):
    if name=='S1':return d.array_geo()
    return json.loads((d.DATA/'geometry.json').read_text())['S2']
def freqstr(f):return str(round(f*1000))
def prepare(name,f):
    name='S1' if name=='S1' else 'S2'
    file=SCR/f'{name}_{freqstr(f)}.npz'
    g=geom(name)
    if file.exists():
        with np.load(file) as x:assert json.loads(str(x['geo']))==g
        return file
    start=d.clock()
    box=d.Box(g,f,'main')
    zp,e=box.fields(N,False);F=box.f
    raw=box.z
    assert len(raw)==1968 and rel(raw,raw.T)<1e-11
    arrays=dict(geo=json.dumps(g),Z=raw,F=F,zp=zp,e=e,B=box.b,q=box.q,
                faces=box.m.faces,vertices=box.m.vertices,wall=box.wall)
    del box
    np.savez(file,**arrays)
    cost=dict(name=name,GHz=f,asym=rel(raw.T,raw),M=len(raw),**d.runtime(start))
    d.dump(DATA/(file.stem+'_assembly.json'),cost)
    print('Assembly',cost,flush=True)
    return file

if __name__=='__main__':
    kernel()
    for f in [3.,2.7,3.15,3.5]:prepare(sys.argv[1],f)
