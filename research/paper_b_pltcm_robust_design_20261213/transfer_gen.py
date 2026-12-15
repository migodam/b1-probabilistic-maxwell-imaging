"""Use the same mechanical and branch error draws as the original S2 lots."""
from common_b import *
from acquisition import noise
from fast import FastBox
import acquire,instrument as ins
from multiprocessing import get_context
root=OUT/'transfer'
proj=Path(os.getenv('PB_PROJ_DATA',HERE/'projection/data'))
def names():return list(dict.fromkeys(read(OUT/'stress_picks.json').values()))
def placement(n,seed):
    g=geom(n);e=np.random.default_rng(seed).uniform(-1,1,(4,12))
    for j,idx in enumerate((d.active,d.hidden)):
        for k,p in zip((('r','u','z','tilt'),('b','br','bz','bt'))[j],e):
            scale=1. if k in ('bt','tilt') else .0003/(299792458./3.e9)
            g[k]=(np.array(g[k])+scale*p[list(idx)]).tolist()
    return g
def one(job):
    n,j=job
    dest=root/'waves'/n/f'{j+1:02d}.npz'
    yfile=root/'legal'/n/dest.name
    if dest.exists() and yfile.exists():return
    for p in (dest,yfile):p.parent.mkdir(exist_ok=True,parents=True)
    t=d.clock();x,ids=acquire.truth('confirm')
    seed=70620100+j*2;g=placement(n,seed)
    assert d.clearance(g)>0
    plan=getplan(n)
    h.plan=lambda key,f:tuple(np.asarray(plan[str(f)][k]) for k in ('codes','route','weights'))
    inp=[];zs=[];res=[];rec=[]
    for i,f in enumerate(h.FS):
        if n=='S2':
            q=np.load(proj/'lots'/f'lot{j+1:02d}_{round(f*1000)}.npz')
            assert json.loads(str(q['geom']))==g and str(q['uid'])==str(ids[j])
            blank,z,r,s=[q[k] for k in ('blank','z','err','recip')]
        else:
            box=FastBox(g,f);blank=box.zp
            tmp=acquire.fields(box,x[j:j+1],True);z,r,s=[u[0] for u in tmp]
            del box
        c=ins.circuit(n,f,'tol100',seed+1)
        inp.append(ins.received(z,c)-ins.received(blank,c)+noise('confirm')[j,i]/np.sqrt(c[2])[:,None])
        res.append(r);rec.append(s);zs.append([blank,z])
    assert max(max(rec),max(res))<1e-9
    safe(dest,geo=json.dumps(g),id=ids[j],seed=seed,z=zs,res=res,rec=rec,**d.runtime(t))
    safe(yfile,y=np.array(inp)[None])
    print(n,j+1,d.runtime(t),flush=True)
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    with get_context('spawn').Pool(int(sys.argv[1])) as w:w.map(one,[(n,j) for j in range(8) for n in names()],chunksize=1)
