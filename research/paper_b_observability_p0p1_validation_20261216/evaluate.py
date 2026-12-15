"""Only run once all predicted endpoints, including the long repeats, are recorded."""
from study import *
from functools import lru_cache
def locked():
    p=WORK/'locked_predictions.json'
    if not p.exists():raise RuntimeError('All blind predictions must be sealed first.')
    items=read(p)['rows']
    assert sum(r['method']=='zero' and r['budget']==48 for r in items)==790
    for r in items:assert (WORK/r['path']).stat().st_size==r['bytes']
    return items
def up(x):
    return x.repeat(2,0).repeat(2,1).repeat(2,2)
def readout(z,f):
    s=h.read(z,f)
    if f==3.:return s[np.ix_(d.hidden,d.hidden)][np.triu_indices(8)]
    return s[np.triu_indices(12)]
@lru_cache(None)
def hold(f):return model('S1',f)
def wave(x,f):
    m=hold(f)
    return readout(v.wave(m,x)[0],f)-readout(m[0],f)
def reference(f):
    with np.load(WORK/'waves'/f'S1_00_{round(1000*f)}.npz') as o:
        return np.stack([readout(z,f)-readout(o['blank'],f) for z in o['z']])
def floor(x):
    return x.reshape(10,8,2,8,2,8,2).mean((2,4,6))
def material(q,truth,P):
    v0=q.reshape((8,)*3)
    m=d.geometry(v0,truth)
    m['floor']=d.rel(up(P),truth)
    m['excess']=la.norm(up(v0-P))/la.norm(truth)
    m['orth_error']=abs(m['rel']**2-m['floor']**2-m['excess']**2)
    assert m['orth_error']<1e-11
    m['mass']=v0.sum()*8/truth.sum()
    return m
def alignment(X):
    from estimate import Bilateral
    rows=[];start=d.clock()
    for n in LAYOUTS:
        m=[model(n,f) for f in h.FS];c=[cfg(n,f) for f in h.FS]
        clean=[]
        for k,f in enumerate(h.FS):
            with np.load(WORK/'waves'/f'{seq(n,0)}_{round(1000*f)}.npz') as r:
                blank=h.block(r['blank'],c[k])[0]
                clean.append(np.stack([h.block(z,c[k])[0]-blank for z in r['z']]))
        y=np.stack(clean,axis=1)
        assert y.shape==(10,4,20,10)
        for j in range(10):
            for delta in ([0.,4.] if n in ('G3','R3') else [0.]):
                args=(m,c,dict(y=y),j,'empty',n)
                p=Bilateral(*args,delta=delta) if delta else v.Raw(*args)
                A,r,*_=p.evaluate(np.zeros(512))
                t=A@X[j].ravel()
                rows.append(dict(layout=n,target=j+1,delta=delta,cosine=-t@r/(la.norm(t)*la.norm(r)),
                                 alignment=-t@r,reversed=int(t@r>0)))
    record('directions.csv',rows)
    d.dump(WORK/'logs/directions.json',d.runtime(start))
def run():
    todos=locked();st=d.clock()
    X=np.load(WORK/'truth/inputs.npz')['x']
    P=floor(X)
    for j in range(10):assert d.rel(P[j],d.resample(X[j],8))<1e-13
    ref=[reference(f) for f in [3.,h.TEST]]
    out=[];raw=[];rows=[]
    for j,(x,p) in enumerate(zip(X,P)):
        rows.append(dict(target=j+1,shape=(['eccentric shell']*3+['hollow']*2+['separated']*3+['irregular']*2)[j],
             seed=16121601+j,peak=x.max(),volume_fraction=np.mean(x>=.30),
             floor=d.rel(up(p),x),projection_iou=d.geometry(p,x)['IoU'],
             H=d.rel(wave(p.ravel(),3.),ref[0][j]),O=d.rel(wave(p.ravel(),h.TEST),ref[1][j])))
    record('targets.csv',rows)
    each=WORK/'held';each.mkdir(exist_ok=True)
    safe(each/'reference.npz',H=ref[0],O=ref[1],projection=P)
    for i,r in enumerate(todos):
        j=r['target']-1
        with np.load(WORK/r['path']) as p:
            t0=d.clock()
            met=material(p['x'],X[j],P[j])
            loc=each/Path(r['path'])
            loc.parent.mkdir(exist_ok=True,parents=True)
            if loc.exists():
                with np.load(loc) as q:predwaves=[q['H'],q['O']]
            else:
                predwaves=[wave(p['x'],f) for f in (3.,h.TEST)]
                safe(loc,H=predwaves[0],O=predwaves[1])
            for k,key in enumerate(('H','O')):
                met[key]=d.rel(predwaves[k],ref[k][j])
                met[key+'_abs']=d.rms(predwaves[k]-ref[k][j])
            met.update(both=int(met['H']<=.1 and met['O']<=.1),rms=float(p['rms']),cost=float(p['cost']),
                       kkt=float(p['kkt']),eq_error=p['hist'][:,6].max(),sec=float(p['sec']),cpu=float(p['cpu']),
                       MiB=float(p['MiB']),stages=' '.join(map(str,p['stages'])),scoring=d.runtime(t0)['sec'])
            raw.append(dict(**r,**met))
        if i%100==0:print('readout',i,len(todos),d.runtime(st),flush=True)
    record('all_estimates.csv',raw)
    lookup={(r['layout'],r['assembly'],r['target'],r['method']):r for r in raw if r['budget']==48}
    sel=[]
    for (n,a,j,method),r in lookup.items():
        if method=='soft':continue
        hit=method=='zero' and n in ARMS and r['rms']>1.25
        sel.append(dict(**r,strategy=method,trigger=int(hit),total_sec=r['sec'],total_cpu=r['cpu'],total_calls=r['nfev']))
        if method=='zero' and n in ARMS:
            rr=lookup[n,a,j,'soft'] if hit else r
            sel.append(dict(**rr,strategy='switched',trigger=int(hit),
                       total_sec=r['sec']+hit*rr['sec'],total_cpu=r['cpu']+hit*rr['cpu'],total_calls=r['nfev']+hit*rr['nfev']))
    assert len(sel)==(790+770+160+40)
    record('results.csv',sel)
    d.dump(WORK/'logs/score.json',d.runtime(st))
    alignment(P)
if __name__=='__main__':run()
