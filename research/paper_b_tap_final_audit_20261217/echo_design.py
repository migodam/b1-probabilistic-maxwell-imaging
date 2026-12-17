"""Equalize the two echo powers only. No spectra or derivatives enter code selection."""
from pb_ops import *
from scipy.spatial import ConvexHull
from scipy.optimize import linprog,minimize
def hull(P):
    eq=ConvexHull(P).equations
    return eq[:,:2],-eq[:,2]
def common(points):
    # closest common normalized point (linf), for convex relaxed / fixed support hulls
    a,b=zip(*(hull(p) for p in points))
    a,b=np.vstack(a),np.concatenate(b)
    ub=np.r_[np.c_[a,np.zeros(len(a))],[[1,0,-1],[0,1,-1],[-1,0,-1],[0,-1,-1]]]
    res=linprog([0,0,1],ub,np.r_[b,1,1,-1,-1],method='highs')
    if res.success:return res.x
def available(p):return (1-FLOOR)*p+FLOOR*p.mean(0)
def gap(P,t):
    a,b=hull(P)
    return float(np.max(a@t-b))
def solve_weights(p,t,w):
    A=np.vstack([np.ones(20),p.T])
    b=np.r_[20.,20*t]
    lp=linprog(np.zeros(20),A_eq=A,b_eq=b,bounds=(FLOOR,None),method='highs')
    if not lp.success:return
    z=minimize(lambda x:.5*np.sum((x-w)**2),lp.x,jac=lambda x:x-w,bounds=[(FLOOR,None)]*20,
      constraints=dict(type='eq',fun=lambda x:A@x-b,jac=lambda x:A),method='SLSQP',options=dict(ftol=1.e-12,maxiter=500))
    for w in [z.x,lp.x]:
        w=np.maximum(w,FLOOR)
        if np.max(abs(A@w-b))<2.e-9:return w
def choose(p,t,idx,w):
    x=solve_weights(p[idx],t,w)
    if x is not None:return idx,x,'original_support'
    if gap(p,t)>1e-10:return
    # inactive codes are legal. Choose nearby states and extreme points.
    d=np.linalg.norm(p-t,axis=1)
    t0=np.argsort(d)[:20]
    for n in [3,5,8,12,16,20]:
        th=np.arange(n)*2*np.pi/n
        hi=np.unique(np.argmax(p@np.array([np.cos(th),np.sin(th)]),axis=0))
        for rest in (idx,t0):
            ind=np.r_[hi,rest[~np.isin(rest,hi)]][:20]
            x=solve_weights(p[ind],t,np.ones(20))
            if x is not None:return ind,x,'new_support'
    # spread a full codebook feasibility solution over at least 20 active states
    for top in [1/19,1/18,1/15,1/10,1/6,1/3,1.]:
        v=linprog(d,A_eq=np.vstack([np.ones(len(p)),p.T]),b_eq=np.r_[1,t],bounds=(0.,top),method='highs')
        if v.success:
            ind=np.argsort(-v.x-1e-12/(d+1))[:20]
            x=solve_weights(p[ind],t,np.ones(20))
            if x is not None:return ind,x,'new_support'
def design(tag,f):
    ref=targets()[f]
    one=np.ones(2)
    P=[];i0=[];w0=[]
    for n in LABEL:
        y=field(tag,n,f)
        P.append(np.vstack([powers(y,f,c) for c in np.array_split(CODES,32)])/ref)
        c,w=schedule('locked_plan',n,f)
        i0.append(np.ravel_multi_index(c.T,(3,)*8));w0.append(w)
    base=[available(p[i]) for p,i in zip(P,i0)]
    near=common(P)
    gapmin=common(base)
    def solutions(t):return [choose(p,t,i,w) for p,i,w in zip(P,i0,w0)]
    t=one
    origin=solutions(one)
    sols=origin
    reason='historical'
    if None in sols:
        assert near is not None,(tag,f,'disjoint full hulls')
        if gapmin is not None:
            t=gapmin[:2];sols=solutions(t);reason='nearest_on_original_support'
        if None in sols:
            candidates=[]
            for p in P:
                t0=near[:2]
                sol=choose(p,t0,np.argsort(la.norm(p-t0,axis=1))[:20],np.ones(20))
                pts=np.argsort(la.norm(p-t0,axis=1))[:20] if sol is None else sol[0]
                candidates.append(pts)
            for n in (4,8,12,16,20):
                subset=[]
                for p,j in zip(P,candidates):
                    th=np.arange(n)*2*np.pi/n
                    hi=np.unique(np.argmax(p@np.array([np.cos(th),np.sin(th)]),axis=0))
                    subset.append(np.r_[hi,j[~np.isin(j,hi)]][:20])
                hit=common([available(p[i]) for p,i in zip(P,subset)])
                if hit is not None:
                    t=hit[:2];sols=[choose(p,t,i,np.ones(20)) for p,i in zip(P,subset)]
                    reason='reselected_support'
                    if None not in sols:break
    assert None not in sols,(tag,f,near,gapmin)
    z=dict(target=(ref*t).tolist(),rule=reason,relaxed_distance=near[-1] if near is not None else None,
       original_support_distance=gapmin[-1] if gapmin is not None else None)
    for j,n in enumerate(LABEL):
        i,w,policy=sols[j]
        valid(CODES[i],w)
        assert np.max(abs(P[j][i].T@w/20-t))<1.e-9
        z[n]=dict(idx=i.tolist(),weights=w.tolist(),power=(P[j][i].T@w/20*ref).tolist(),
                  full_hull_gap=gap(P[j],one),fixed_hull_gap=gap(base[j],one),historical_witness=origin[j] is not None,
                  policy=policy,n_old=len(set(i0[j])&set(i)),max_dw=float(w.max()))
    print(tag,f,reason,t,[(n,z[n]['full_hull_gap'],z[n]['n_old'],z[n]['max_dw']) for n in LABEL],flush=True)
    return z
if __name__=='__main__':
    for tag in (sys.argv[1:] or ['F18','F22']):
        t=stat()
        z={f:design(tag,f) for f in TONES}
        z['cost']=cost(t)
        (OUT/(name(tag)+'.json')).write_text(json.dumps(z,indent=1)+'\n')

