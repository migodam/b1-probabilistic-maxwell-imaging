"""Physical power matching. Select distinct code/route pairs, then program dwell time."""
from stage import cal,pool
import design as d,model,hardware as h,numpy as np,json
from scipy.optimize import linprog,minimize
from scipy.spatial import ConvexHull
def dwell(p,target,floor=.01):
    a=np.vstack([np.ones(len(p)),(p/target-1).T])
    b=np.array([len(p),0,0])
    start=linprog(np.zeros(len(p)),A_eq=a,b_eq=b,bounds=(floor,10.),method='highs')
    if not start.success:return None
    res=minimize(lambda w:(.5*np.sum((w-1)**2),w-1),start.x,jac=True,bounds=[(floor,10.)]*len(p),
        constraints=[dict(type='eq',fun=lambda w:a@w-b,jac=lambda w:a)],method='SLSQP',options={'ftol':1e-11,'maxiter':160})
    w=res.x
    if max(abs(a@w-b))>1e-7 or min(w)<floor-1e-8:return None
    return w
def directions(z,e,q,f,indices,route,t):
    # All 4^3 amplitude cells, measured in the metric of the thermal noise.
    L,ix=h.states(f,h.CODES[indices],route[indices])
    J=[]
    for k in range(0,len(indices),32):
        ii=h.drive(z,L[k:k+32],ix[k:k+32])[1]*t
        J.append(d.jac(e,ii,q).reshape(len(ii),10,4,2,4,2,4,2).sum((3,5,7)).reshape(len(ii),10,64))
    a=np.concatenate(J)
    return np.concatenate((a.real,a.imag),1)/h.SIG*.1
def select(arm,f,p,target,rng,circuit=None):
    route=np.arange(len(p))%16 if arm=='S3' and f!=3 else np.zeros(len(p),int)
    a=model.model('S1' if arm=='S1' else 'S2',f)
    zb,e=d.material(a,d.ball(8))
    t=h.gain(arm)
    y=p/target-1
    # Include supports in angular sectors so the target is strictly inside.
    theta=np.arange(360)*np.pi/180
    angular=np.stack([np.cos(theta),np.sin(theta)])
    extremes=np.unique(np.argmax(y@angular,axis=0))
    dist=np.linalg.norm(y,axis=1)
    idx=np.unique(np.r_[extremes,rng.choice(len(p),340,replace=False),np.argsort(dist)[:80]])
    fun,t=circuit if circuit else (directions,t)
    J=fun(zb,e,a[-1],f,idx,route,t)
    win=None
    for beta in [.10,.3,.9,1.5,3.]:
        S=np.eye(64);chosen=[]
        for k in range(20):
            # Exact marginal block logdet minus a calibration feasibility penalty.
            blocks=(J@S)@J.transpose(0,2,1)
            values=np.linalg.slogdet(np.eye(20)+blocks)[1]-beta*np.log1p(dist[idx]**2)
            if k<6:
                direction=angular[:,k*60]
                d0=y[idx]@direction
                pos=d0>np.percentile(d0,88)
                values+=np.where(pos,.8,0.)
            values[chosen]=-np.inf
            j=int(np.argmax(values));chosen.append(j)
            C=J[j]@S
            S-=C.T@np.linalg.solve(np.eye(20)+C@J[j].T,C)
            S=(S+S.T)/2
        chosen=idx[chosen]
        # If necessary use a small number of enclosing atoms in place of trailing codes.
        eq=np.vstack([np.ones(len(p)),y.T])
        for nfix in [0,3,6,9,12,15]:
            fix=chosen[:20-nfix].tolist()
            for j in range(nfix//3):
                rest=np.setdiff1d(idx,fix)
                c=dist[rest]+rng.uniform(.0,.4,len(rest))
                b0=linprog(c,A_eq=eq[:,rest],b_eq=[1,0,0],bounds=(0,None),method='highs')
                if not b0.success:break
                fix.extend(rest[b0.x>1.e-9].tolist())
            if len(fix)!=20:continue
            ids=np.array(fix)
            w=dwell(p[ids],target,.035)
            if w is None:continue
            B=J[np.searchsorted(idx,ids)]*np.sqrt(w)[:,None,None];B=B.reshape(-1,64)
            score=np.linalg.slogdet(np.eye(64)+B.T@B)[1]-.05*np.sum((w-1)**2)
            if win is None or score>win[0]:win=(score,ids,w)
            break
    assert win is not None,(arm,f)
    score,ids,w=win
    matched=w@p[ids]/20
    return dict(codes=h.CODES[ids].astype(int),route=route[ids],weights=w),dict(arm=arm,f=f,nroute=len(set(route[ids])),min_w=w.min(),max_w=w.max(),p1=10*np.log10(matched[0]),pb=10*np.log10(matched[1]),err_db=max(abs(10*np.log10(matched/target))),score=score)
def run():
    layout=json.loads((d.DATA/'frozen_layout.json').read_text())
    plans={k:{} for k in ('S1','S2','S3')};rows=[]
    rng=np.random.default_rng(20261213)
    for f in [3.,2.7,3.15,3.5]:
        st=d.clock()
        p=pool(layout['chosen'],f)
        target=np.array(layout['targets'][str(f)]['point'])
        for arm,pa in zip(plans,p):
            plans[arm][str(f)],row=select(arm,f,pa,target,rng);row.update(d.runtime(st));st=d.clock()
            rows.append(row);print(row,flush=True)
        d.table(d.DATA/'echo.csv',rows)
        d.dump(d.DATA/'plans_partial.json',plans)
    assert max(r['err_db'] for r in rows)<1.e-5
    d.dump(d.DATA/'plans.json',plans)
if __name__=='__main__':run()

