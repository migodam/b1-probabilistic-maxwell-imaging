from common_b import *
from scipy.spatial.distance import pdist
from multiprocessing import get_context
def modes(box):
    r=box.z.real
    l,U=la.eigh(box.z.imag,r,driver='gvd')
    w=np.sum((U.T@box.b[:,d.active])**2,axis=1)/(1+l*l)
    idx=np.flatnonzero(np.r_[True,np.diff(l)>1e-7*(1+abs(l[:-1]))])
    a=np.add.reduceat(w,idx)
    return a.sum()**2/(a@a),len(a)
def one(name):
    path=OUT/'coarse'/f'{name}.json'
    if path.exists():return read(path)
    g=gs()[name];t=d.clock();n=6
    u=dict(id=name,separation=pdist(d.stations(g)[0]).min(),gap=d.clearance(g))
    js=[];hs=[];tm=[];ms=[];err=[];z=[];zb=[];powers=[];rr=[];mt=0.
    for f in h.FS:
        b=d.Box(g,f,'coarse')
        tt=time.perf_counter();tcm,groups=modes(b);mt+=time.perf_counter()-tt
        tm.append(tcm);a=(*b.fields(n,True),b.q)
        j,k,y,r=block(a,f,basecfg(f),d.ball(n))
        js.append(j);hs.append(k);err.append(r)
        p=h.powers(a[0],y,f,h.CODES)
        powers.append(10*np.log10(h.powers(a[0],y,f,d.CODES).mean(0)/target[f]))
        ms.append(first_margin(p,f));z.append(a[0]);zb.append(y);rr.append(d.rel(b.z,b.z.T))
        del b,a
    row=dict(**u,**metric(np.vstack(js),hs,n),TCM=np.mean(tm),margin=min(ms),echo0_db=np.max(abs(np.asarray(powers))),res=max(err),sym=max(rr),tcm_s=mt,**d.runtime(t))
    safe(path.with_suffix('.npz'),z=z,zb=zb,TCM=tm,margin=ms,echo_db=powers)
    d.dump(path,row)
    print(name,row['rank'],row['odd'],round(row['margin'],3),round(row['sec'],2),flush=True)
    return row
if __name__=='__main__':
    (OUT/'coarse').mkdir(exist_ok=True)
    designs=sample();d.dump(OUT/'candidates.json',designs)
    with get_context('spawn').Pool(int(sys.argv[1]) if len(sys.argv)>1 else 3) as worker:rows=worker.map(one,designs,chunksize=1)
    d.table(OUT/'pool.csv',rows)
