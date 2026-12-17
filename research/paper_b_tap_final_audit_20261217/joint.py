"""A constructive dual-echo feasibility test across BOTH meshes. Derivative free.
The support function of 20-code, floor-constrained designs is analytic.
"""
from echo_design import *
from scipy.optimize import minimize_scalar

MESHES=('F18','F22')
def extreme(p,v):
    a=p@v
    idx=np.argpartition(-a,19)[:20]
    idx=idx[np.lexsort((idx,-a[idx]))]
    power=(1-FLOOR)*p[idx[0]]+FLOOR*p[idx].mean(0)
    return idx,power
def separator(p):
    def value(v):return v@(1.-extreme(p,v)[1])
    hits=[]
    for a,b in product((-1.,1.),repeat=2):
        v=lambda t:np.array([a*t,b*(1-t)])
        opt=minimize_scalar(lambda t:-value(v(t)),bounds=(0,1),method='bounded',options={'xatol':1.e-14})
        hits.extend((value(v(t)),v(t)) for t in [0.,opt.x,1.])
    return max(hits,key=lambda x:x[0])
def pair(z,f):
    # Stage 2. Use the direction attaining the strongest lower bound on target drift.
    ref=targets()[f]
    data={}
    for tag,n in product(MESHES,LABEL):
        y=field(tag,n,f)
        p=np.vstack([powers(y,f,c) for c in np.array_split(CODES,32)])/ref
        c,w=schedule('locked_plan',n,f)
        idx=np.ravel_multi_index(c.T,(3,)*8)
        gap0,v=separator(p)
        I,pt=extreme(p,v)
        data[tag,n]=dict(p=p,v=v,lower=gap0,I=I,maxpower=pt,i0=idx,w0=w)
    anchor=max(data.values(),key=lambda d:d['lower'])
    lo=max(anchor['lower'],0.)
    v=anchor['v']
    def search(d,t):
        p=d['p'];idx=d['i0'];w=d['w0']
        def test(ind,w,policy):
            if len(ind)!=20 or (np.abs(p[ind].mean(0)-t)>1.e10).any():return
            if np.any(t>p[ind].max(0)+1.e-10) or np.any(t<p[ind].min(0)-1.e-10):return
            x=solve_weights(p[ind],t,w)
            if x is not None:return ind,x,policy
        first=test(idx,w,'original_support')
        if first:return first
        q=choose(p,t,idx,w)
        if q is not None:return q
        for dr in (d['v'],v):
            for m in [0,1.e-7,-1.e-7,.001,-.001,.01,-.01,.05,-.05]:
                direction=dr+np.array([dr[1],-dr[0]])*m
                i=extreme(p,direction)[0]
                r=test(i,np.ones(20),'facet')
                if r:return r
                close=np.argsort(np.linalg.norm(p-t,axis=1)+np.maximum(0.,(t-p)@direction)*20)
                for b in [2,5,10,15,19]:
                    j=np.r_[i[:b],close[~np.isin(close,i[:b])]][:20]
                    r=test(j,np.ones(20),'facet_plus_local')
                    if r:return r
    # Select the closest certified legal point along the diagonal into the hull.
    for eps in [0.,1.e-8,1.e-7,1.e-6,1.e-5,1.e-4,1.e-3,.002,.005,.01,.02,.03,.04,.05,.06,.1,.15]:
        t=np.ones(2)-(lo+eps)*np.sign(v)
        sols={}
        for h,d in data.items():
            sol=search(d,t)
            if sol is None:break
            sols[h]=sol
        if len(sols)==4:break
    else:raise ValueError((f,'check supports',v,lo))
    print(f,'joint',t,'lower gap',lo,'slack',eps,flush=True)
    for tag in MESHES:
        r=dict(target=(t*ref).tolist(),rule='historical' if np.all(t==1.) else 'joint_two_mesh',dual_lower=lo,excess=eps)
        for n in LABEL:
            d=data[tag,n];p=d['p']
            i,w,method=sols[tag,n]
            valid(CODES[i],w)
            assert np.max(abs(w@p[i]/20-t))<1e-9
            r[n]=dict(idx=i.tolist(),weights=w.tolist(),power=(w@p[i]/20*ref).tolist(),
                full_hull_gap=gap(p,np.ones(2)),fixed_hull_gap=gap(available(p[d['i0']]),np.ones(2)),
                signed_lb=d['lower'],normal=d['v'].tolist(),normal_power=d['maxpower'].tolist(),facet_idx=d['I'].tolist(),
                policy=method,n_old=len(set(i)&set(d['i0'])),max_dw=float(w.max()))
            print(tag,n,d['lower'],d['v'],method,w.max(),flush=True)
        z[tag][f]=r
def execute(tag):
    for n in LABEL:sv(rankpath('J'+tag[1:],n),tag,n,tag+'_common')
if __name__=='__main__':
    start=stat()
    z={tag:{} for tag in MESHES}
    for f in TONES:pair(z,f)
    for tag in MESHES:
        z[tag]['cost']=cost(start)
        (OUT/(tag+'_common.json')).write_text(json.dumps(z[tag],indent=1)+'\n')
    for tag in MESHES:execute(tag)
