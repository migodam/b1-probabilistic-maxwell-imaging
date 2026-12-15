"""Offline generation. Never called in the inverse process."""
from common_b import *
from fast import FastBox
import acquire,instrument
from multiprocessing import get_context
def layout(name):return getplan(name)
def noise(key):
    rng=np.random.default_rng(dict(new=13122026,confirm=13122029)[key])
    shape=(8,4,20,10)
    return h.SIG*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))
def seedlist(key):
    p=read(OUT/'picks.json')
    if key=='confirm':return list(dict.fromkeys(p[k] for k in ['S1','S2','R','PL3','PL4','D']))+['B031']
    modal=max(csvread(OUT/'tcm.csv'),key=lambda r:float(r['main']))['id']
    return list(dict.fromkeys([*p.values(),*read(OUT/'shortlist.json')['R'],'B031','G019',modal]))
def acquire_one(args):
    name,key=args
    folder=OUT/'waves'/key;folder.mkdir(parents=True,exist_ok=True)
    legal=OUT/'legal'/key;legal.mkdir(parents=True,exist_ok=True)
    dest=legal/(name+'.npz')
    if dest.is_file():return
    x,ids=acquire.truth(key);g=geom(name);plan=layout(name)
    meas=[];st=d.clock()
    for f in h.FS:
        ts=d.clock()
        path=folder/f'{name}_{f}.npz'
        if name in ('S1','S2'):path=acquire.file(name,'main',key,f)
        if not path.exists():
            b=FastBox(g,f)
            z,r,s=acquire.fields(b,x,True)
            assert max(r)<1e-9 and max(s)<1e-9
            safe(path,blank=b.zp,z=z,id=ids,err=r,recip=s,**d.runtime(ts))
            del b,z
        data=np.load(path)
        np.testing.assert_array_equal(data['id'],ids)
        cfg=config(plan,f)
        eps=noise(key)[:,h.FS.index(f)]/np.sqrt(cfg[2])[None,:,None]
        m=np.stack([h.block(y,cfg)[0] for y in data['z']])-h.block(data['blank'],cfg)[0]
        meas.append(m+eps)
        print(name,key,f,d.runtime(ts),flush=True)
    safe(dest,y=np.stack(meas,1),**d.runtime(st))
if __name__=='__main__':
    key=sys.argv[1]
    if key=='named':jobs=[(k,'new') for k in sys.argv[3:]]
    else:jobs=[(i,key) for i in seedlist(key)]
    with get_context('spawn').Pool(int(sys.argv[2])) as w:w.map(acquire_one,jobs,chunksize=1)
