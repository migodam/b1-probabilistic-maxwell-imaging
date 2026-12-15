"""Two echo equalities. Optimisation sees only powers and the former acquisition time."""
from core import *
from scipy.optimize import linprog,minimize
LOW=.035/20
OPTIONS={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9}
PLANS=WORK/'plans';PLANS.mkdir(exist_ok=True)
def echo(ts,f,n):
    return np.hstack([powers(t,n,f)/cb.target[f] for t in ts]).T
def system(ts,f,policy):
    # P1^t w1 - P2^t w2 = b (normalised weights). Extra rows constrain target transfer.
    p,q=[echo(ts,f,n) for n in ARP]
    if policy=='history':return la.block_diag(p,q),np.ones(2*len(p))
    m=np.column_stack([p,-q]);b=np.zeros(len(m))
    if policy=='within':return m,b
    if policy=='common':
        z=p[2:]-np.tile(p[:2],(len(ts)-1,1))
        return np.vstack((m,np.c_[z,z*0])),np.r_[b,np.zeros(len(z))]
    if policy=='anchor':
        return np.vstack((m,np.c_[p[:2],p[:2]*0])),np.r_[b,1.,1.]
    raise ValueError(policy)
def lp(A,b,lo=0.,cap=1.):
    u=len(A);n=A.shape[-1]//2
    S=la.block_diag(*[np.ones((1,n))]*2)
    # min infinity-norm residual on the full action hull. A dual direction
    # is checked by a separate support maximization, not the solver's status.
    U=np.c_[np.vstack([A,-A]),-np.ones(u*2)]
    r=linprog(np.r_[np.zeros(2*n),1.],U,np.r_[b,-b],np.c_[S,[0,0]],[1.,1.],
                 bounds=[(lo,cap)]*(2*n)+[(0,None)],options=OPTIONS)
    if not r.success:raise RuntimeError(r.message)
    a1,a2=np.split(r.ineqlin.marginals,2)
    v=a1-a2
    def support(x):
        y=np.sort(x)[::-1];z=np.clip(1-n*lo-np.arange(n)*(cap-lo),0,cap-lo)
        return np.sum(x)*lo+y@z
    upper=sum(support(x) for x in np.split(v@A,2))
    sep=v@b-upper
    if r.fun>2e-7:assert sep>0 and abs(sep-r.fun)<1e-5,(sep,r.fun)
    return r.fun,r.x[:-1],v,upper,sep
def columns(ix):
    return np.r_[ix[0],ix[1]+len(h.CODES)]
def closest(A,b,ix,ixold,xold,seed,cap=1.):
    new=np.zeros(A.shape[1]);new[columns(ixold)]=xold
    mu=new[columns(ix)]
    C=np.vstack([la.block_diag(*[np.ones((1,len(k))) for k in ix]),A[:,columns(ix)]])
    rhs=np.r_[1,1,b]
    U,s,V=la.svd(C,full_matrices=False)
    good=s>1.e-11*s.max()
    C0=V[good];y=(U[:,good].T@rhs)/s[good]
    # Strictly convex quadratic, minimum Euclidean time change on this support.
    obj=lambda x:.5*np.sum((x-mu)**2)
    sol=minimize(obj,seed,jac=lambda x:x-mu,method='SLSQP',bounds=[(LOW,cap)]*40,
        constraints=[dict(type='eq',fun=lambda x:C0@x-y,jac=lambda x:C0)],options=dict(ftol=1e-13,maxiter=600))
    u=sol.x if sol.success else seed.copy()
    for it in range(3):
        free=u>LOW+1.e-9;u[~free]=LOW
        u[free]+=la.lstsq(C[:,free],rhs-C@u)[0]
    if np.min(u)<LOW-1e-10 or la.norm(C@u-rhs,np.inf)>5e-10:raise ArithmeticError((np.min(u),C@u-rhs))
    return u,2*obj(u),int(sol.success)
def select(ts,f,policy):
    A,b=system(ts,f,policy)
    base=[codes(n,f) for n in ARP];old=[p[0] for p in base];xold=np.concatenate([p[1]/20 for p in base])
    ps=columns(old)
    fixed=lp(A[:,ps],b,LOW)
    full=fixed if fixed[0]<5e-10 else lp(A,b)
    audit=dict(solvers='+'.join(ts),policy=policy,GHz=f,fixed_minimax=fixed[0],all_minimax=full[0],
        direction=' '.join('%.17g'%k for k in full[2]) if full[0]>1e-8 else '',
        support=full[3] if full[0]>1e-8 else '',separation=full[4] if full[0]>1e-8 else '',
        selection='none',moved='',change='',quadratic_ok='')
    if full[0]>1e-8:return None,audit
    def supports():
        if fixed[0]<5e-10:
            yield old,'original',fixed[1]
            return
        seen=set()
        # Determine new codes solely from power vectors. Start with dispersed
        # representations then relax the cap. Complete the support to 20 codes.
        for cap in (.07,.095,.125,.20,.35,.55,1.):
            trial=lp(A,b,0,cap)
            if trial[0]>1e-8:continue
            for extend in ('old','low','near'):
                ix=[]
                for j,r in enumerate(np.split(trial[1],2)):
                    active=list(np.flatnonzero(r>5.e-10));aa=np.argsort(-r)
                    if len(active)>20:active=aa[:20].tolist()
                    X=A[:,j*6561:(j+1)*6561];z=X@r
                    order={'old':old[j][np.argsort(-base[j][1])],
                           'near':np.argsort(la.norm(X-z[:,None],axis=0)),
                           'low':np.argsort(la.norm(X,axis=0))}[extend]
                    for a in order:
                        if len(active)>=20:break
                        if a not in active:active.append(a)
                    ix.append(np.array(active))
                key=tuple(np.sort(columns(ix)))
                if key in seen:continue
                seen.add(key)
                sol=lp(A[:,columns(ix)],b,LOW)
                if sol[0]<5e-10:yield ix,'expanded',sol[1]
    for ix,how,u in supports():
        try:x,delta,flag=closest(A,b,ix,old,xold,u)
        except ArithmeticError:continue
        assert np.max(abs(A[:,columns(ix)]@x-b))<=1e-9
        audit.update(selection=how,moved=40-len(np.intersect1d(columns(ix),ps)),change=delta,quadratic_ok=flag)
        return {n:(i,w*20) for n,i,w in zip(ARP,ix,np.split(x,2))},audit
    audit.update(selection='support_unresolved')
    return None,audit
def name(ts,policy):
    return '_'.join([*ts,policy])
def store(ts,policy):
    dest=PLANS/(name(ts,policy)+'.json')
    if dest.exists():return read(dest)
    t=d.clock()
    logs=[];out={};checks=[]
    for f in FOUR:
        data,row=select(ts,f,policy)
        if data is not None:
            out[fmt(f)]={n:dict(indices=ids.tolist(),weights=w.tolist()) for n,(ids,w) in data.items()}
            allpairs=[]
            for model in ts:
                pair=[];actual=[]
                for n,(ids,w) in data.items():
                    assert len(np.unique(ids))==20 and abs(w.sum()-20)<5e-10 and w.min()>=.035-1e-9
                    a=get(model,n,f)
                    E=w@h.powers(a['z'],a['z16'],f,h.CODES[ids])/20.
                    actual.append(E)
                    pair.append(E/cb.target[f])
                gap=abs(pair[0]-pair[1])
                checks.append(dict(plan=name(ts,policy),policy=policy,solver=model,GHz=f,selection=row['selection'],
                    first1=actual[0][0],first2=actual[1][0],sphere1=actual[0][1],sphere2=actual[1][1],relative_first=pair[0][0],relative_sphere=pair[0][1],
                    first_gap=gap[0],sphere_gap=gap[1],max_relative=np.max(gap/pair[0])))
                assert np.max(gap/np.array(pair[0]))<1.e-9
                allpairs+=pair
            if policy=='history':assert np.max(abs(np.array(allpairs)-1))<1e-9
            if policy=='common':assert np.max(np.ptp(allpairs,axis=0))<1e-9
            if policy=='anchor':assert np.max(abs(np.array(allpairs[:2])-1))<1e-9
        logs.append(row)
    obj=dict(plan=name(ts,policy),policy=policy,solvers=ts,complete=len(out)==4,series=out,audit=logs,checks=checks,**d.runtime(t))
    d.dump(dest,obj)
    print(name(ts,policy),len(out),[a['selection'] if a['selection']!='none' else round(a['all_minimax'],5) for a in logs],flush=True)
    return obj
def gather():
    rows=[];audit=[];checks=[]
    for path in sorted(PLANS.glob('*.json')):
        a=read(path)
        for row in a['audit']:audit.append(dict(plan=a['plan'],complete=int(a['complete']),**row))
        for row in a['checks']:checks.append(dict(complete=int(a['complete']),**row))
        if a['complete']:
            for f,both in a['series'].items():
                for n,p in both.items():
                    for i,w in zip(p['indices'],p['weights']):
                        rows.append(dict(plan=a['plan'],layout=n,GHz=f,code=''.join(map(str,h.CODES[i])),dwell=w))
    record('balance.csv',audit);record('echo_check.csv',checks);record('schedule.csv',rows)
def run(config):
    for code in config:
        ts=code.split('+')
        if not all(has(t,True) for t in ts):continue
        for policy in (['history','within'] if len(ts)==1 else ['history','anchor','common','within']):
            store(ts,policy)
    gather()
if __name__=='__main__':run(sys.argv[1:])
