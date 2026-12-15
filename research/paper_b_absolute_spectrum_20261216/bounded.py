"""Supplementary test. Prevent a long exposure on one setting, using only calibrated powers."""
from common_codes import *
TAGS=['RWG','A6','A7','P6','P7']
CAP=.2
def bound_support(n,f):
    old,w=codes(n,f);state=old.copy()
    P=np.stack([powers(t,n,f)/cb.target[f]-1 for t in TAGS])
    def check(q):
        m=q[state].T
        A=np.vstack([np.ones(20),m])
        return linprog(np.zeros(20),A_eq=A,b_eq=[1.,0.,0.],bounds=(LOW,CAP),options=OPTIONS).success
    def valid():return all(check(z) for z in P)
    # For one echo projection, the support is just the weighted sum of
    # sorted projections. Use normals only to propose candidates. Final
    # feasibility is checked by equality-constrained linear programming.
    weights=LOW+np.clip(1.-20*LOW-np.arange(20)*(CAP-LOW),0,CAP-LOW)
    if valid():return state
    angles=np.arange(256)*(2*np.pi/256)
    unit=np.stack([np.cos(angles),np.sin(angles)])
    def worst():
        L=P[:,state]@unit
        return np.einsum('s,msi->mi',weights,np.sort(L,axis=1)[:,::-1])
    m=worst()
    for step in range(20):
        g=np.unravel_index(np.argmin(m),m.shape)
        vector=unit[:,g[1]]
        # Add support in the worst direction (and a small fan of nearby directions).
        cand=set()
        for a in [-3,-1,0,1,3]:
            line=P[g[0]]@unit[:,(g[1]+a)%len(angles)]
            cand.update(np.argsort(-line)[:26])
        cand-=set(state)
        slots=np.flatnonzero(old==state)
        options=[]
        for j in slots:
            for k in sorted(cand):
                state[j]=k
                score=worst().min()
                options.append((min(score,.012),-w[j],-int(k),int(j)))
                state[j]=old[j]
        good=False
        for value,_,neg,j in sorted(options,reverse=True)[:15]:
            state[j]=-neg
            if valid():return state
            trial=worst()
            if np.min(trial)>np.min(m)+1e-10:
                m=trial;good=True;break
            state[j]=old[j]
        if not good:raise RuntimeError((n,f,step,m.min()))
    raise RuntimeError('20-state support exhausted')
def run():
    out=[];plans={}
    for t in TAGS:plans[t]=dict(plan='Limit4_'+t,policy='capped',complete=True,solvers=[t],audit=[],checks=[],series={})
    for f in FOUR:
        ix=[bound_support(n,f) for n in ARP]
        old=[codes(n,f)[0] for n in ARP];xold=np.concatenate([codes(n,f)[1]/20 for n in ARP])
        moved=sum(int(np.sum(i!=a)) for i,a in zip(ix,old))
        print(f,'changed',moved,flush=True)
        for t in TAGS:
            p=plans[t];A,b=system([t],f,'history')
            u=lp(A[:,columns(ix)],b,LOW,CAP)
            assert u[0]<5e-10
            z,delta,flag=closest(A,b,ix,old,xold,u[1],CAP)
            y={};r=[]
            for n,i,w,a in zip(ARP,ix,np.split(20*z,2),old):
                y[n]=dict(indices=i.tolist(),weights=w.tolist())
                q=get(t,n,f);s=w@h.powers(q['z'],q['z16'],f,h.CODES[i])/20
                assert w.min()>=.035-1e-9 and w.max()<=4+1e-9 and abs(w.sum()-20)<1e-9 and np.max(abs(s/cb.target[f]-1))<1e-9
                out.append(dict(solver=t,layout=n,GHz=f,changed=int(np.sum(i!=a)),minimum=w.min(),maximum=w.max(),effective_count=400/(w@w),
                      first=s[0],sphere=s[1],relative_error=np.max(abs(s/cb.target[f]-1))))
                r.append(s)
            g,h0=np.array(r)/cb.target[f];gap=abs(g-h0)
            p['series'][fmt(f)]=y
            p['checks'].append(dict(plan=p['plan'],policy=p['policy'],solver=t,GHz=f,selection='shared',
                 first1=r[0][0],first2=r[1][0],sphere1=r[0][1],sphere2=r[1][1],relative_first=g[0],relative_sphere=g[1],
                 first_gap=gap[0],sphere_gap=gap[1],max_relative=np.max(gap/g)))
            p['audit'].append(dict(solvers=t,policy=p['policy'],GHz=f,fixed_minimax=lp(A[:,columns(old)],b,LOW,CAP)[0],all_minimax=0.,
                 direction='',support='',separation='',selection='shared',moved=moved,change=delta,quadratic_ok=flag))
    for p in plans.values():d.dump(PLANS/(p['plan']+'.json'),p)
    record('capped.csv',out);gather()
if __name__=='__main__':run()
