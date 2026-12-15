"""Sealed offline finite-assembly generator. Every point uses rebuilt Galerkin coupling."""
from common_b import *
from fast import FastBox
from rugged import draw,hook,tang,ins
import acquire,fine
from acquisition import noise
from multiprocessing import get_context
DOSES={'nom8':(0,'perfect'),'elec8':(0,'components'),'tilt8':(0,'joint'),'m05':(.05,'joint'),
       'm10':(.10,'joint'),'m30':(.30,'joint'),'m50':(.50,'joint'),'place30':(.30,'place')}
def endpoint(name,key,j):
    return OUT/'stress'/key/name/('%02d.npz'%(j+1))
def generate(args):
    name,key,j=args
    fn=endpoint(name,key,j)
    if fn.is_file():return
    fn.parent.mkdir(parents=True,exist_ok=True)
    st=d.clock();hook(name);g=gs()[name]
    mm,mode=DOSES[key]
    moves,e=draw(898150+j,mm,mode)
    if mode=='perfect':moves*=0;e*=0
    geo=tang.perturb(g,moves);gap=d.clearance(geo)
    assert gap>0
    x=d.resample(acquire.truth('new')[0][j],8).ravel()
    nz=np.flatnonzero(x);delta=[];zall=[];eq=[]
    for i,f in enumerate(h.FS):
        cfg=tang.full_circuit(name,f,e)
        if not moves.any():
            a=assembled(name,f)
            z,E,err=v.wave(a,x)
            z0=a[0]
        else:
            b=FastBox(geo,f)
            a=fine.restrict(b,8,nz)
            z,E=d.material(a,x[nz]);z0=b.zp
            err=la.norm(E-a[1]-a[2]@(np.repeat(x[nz],3)[:,None]*E))/la.norm(E)
            del b
        eq.append(err);zall.append([z0,z])
        delta.append(ins.received(z,cfg)-ins.received(z0,cfg)+noise('new')[j,i]/np.sqrt(cfg[2])[:,None])
        del a
    assert max(eq)<1e-8
    safe(fn,z=zall,moves=moves,e=e,res=max(eq),gap=gap,**d.runtime(st))
    legal=OUT/'legal'/key/name
    legal.mkdir(parents=True,exist_ok=True)
    safe(legal/fn.name,y=np.array(delta)[None])
    print(name,key,j+1,round(d.runtime(st)['sec'],2),flush=True)
def run(names,njob):
    args=[(name,key,j) for key in DOSES for j in range(8) for name in names]
    with get_context('spawn').Pool(njob) as w:w.map(generate,args,chunksize=1)
if __name__=='__main__':
    names=sys.argv[2:] or list(dict.fromkeys(read(OUT/'stress_picks.json').values()))
    run(names,int(sys.argv[1]))
