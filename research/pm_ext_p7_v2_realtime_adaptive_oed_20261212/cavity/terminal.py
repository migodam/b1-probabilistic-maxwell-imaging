"""Common bounded Maxwell MAP endpoint. Only equations, measured waves and nominal switches are used."""
from common import *
from scipy.optimize import minimize
from scipy.linalg import solve
from concurrent.futures import ProcessPoolExecutor
TOL=1e-4
LIMIT=256
def inf(v):return float(np.max(np.abs(v)))
def kkt(x,g):return inf(x-np.clip(x-g,0.,4.))
def quadratic(H,g,x):
    """Primal-dual active-set inner QP with bounded L-BFGS fallback on cycling."""
    b=H@x-g
    z=x.copy()
    d=np.diag(H)
    seen=set()
    for n in range(30):
        r=H@z-b
        test=z-r/d
        lo=test<=0
        hi=test>=4
        fr=~(lo|hi)
        state=lo.tobytes()+hi.tobytes()
        if state in seen:break
        seen.add(state)
        z[lo]=0;z[hi]=4
        if fr.any():
            rhs=b[fr]
            if hi.any():rhs=rhs-4*H[np.ix_(fr,hi)].sum(1)
            z[fr]=solve(H[np.ix_(fr,fr)],rhs,assume_a='pos',check_finite=False)
        if z.min()>=-1e-10 and z.max()<=4+1e-10 and kkt(z,H@z-b)<1e-7:
            return np.clip(z,0.,4.),n+1
    def value(t):
        v=t-x
        hv=H@v
        return float(.5*(hv@v)+g@v),g+hv
    result=minimize(value,x,jac=True,method='L-BFGS-B',bounds=[(0.,4.)]*len(x),
                    options=dict(maxiter=300,ftol=1e-14,gtol=1e-8,maxcor=16))
    return result.x,-int(result.nit)
def evaluate(state,x,P,gamma,y,sigma):
    s,ds=z_to_s(*state.forward(x,jac=True))
    w=load(s,ACTIVE4,gamma)[0]
    J=(transfer_jac(s,ds,gamma)/sigma[:,None,None]).reshape(-1,len(x))
    r=((realwave(w)-realwave(y))/sigma[:,None]).ravel()
    data=float(r@r)
    g=J.T@r+P@x
    H=J.T@J+P
    return .5*(data+float(x@P@x)),g,H,w,s,data
def invert(model,P,gamma,y,sigma,limit=LIMIT):
    start=perf_counter();cpu=process_time()
    state=Verified(model)
    x=np.zeros(216)
    value,g,H,w,S,data=evaluate(state,x,P,gamma,y,sigma)
    records=[[perf_counter()-start,value,data,kkt(x,g),1,0,0,0,0]]
    xs=[x.copy()]
    stop='trial cap'
    eta=0.
    while state.calls<limit:
        if kkt(x,g)<=TOL:
            stop='projected gradient'
            break
        Hd=H+eta*np.eye(len(x))
        z,inner=quadratic(Hd,g,x)
        v=z-x
        slope=g@v
        if slope>=0:
            v=np.clip(x-g/np.diag(Hd),0.,4.)-x
            slope=g@v
        if slope>=0:
            stop='non-descent'
            break
        # Reject steps unless the *full* Maxwell objective at the trial satisfies Armijo.
        accepted=False
        for back in range(10):
            a=.5**back
            test=z.copy() if back==0 and np.all(v==z-x) else np.clip(x+a*v,0.,4.)
            trial,grad,hess,wave,s,dis=evaluate(state,test,P,gamma,y,sigma)
            accepted=bool(trial<=value+.0001*a*slope)
            records.append([perf_counter()-start,trial,dis,kkt(test,grad),int(accepted),a,inner,eta,inf(test-x)])
            xs.append(test)
            if accepted:
                x,value,g,H,w,S,data=test,trial,grad,hess,wave,s,dis
                eta=(max(1.,eta*2) if back>=2 else .25*eta)
                if eta<1e-5:eta=0.
                break
            if state.calls>=limit:break
        if not accepted:
            eta=max(1.,10*eta)
            if eta>1e8:
                stop='backtracking failed'
                break
    optimal=kkt(x,g)
    if optimal<=TOL:stop='projected gradient'
    receipt=dict(fit_s=perf_counter()-start,fit_cpu_s=process_time()-cpu,fit_success=optimal<=TOL,
                 kkt=optimal,nfev=state.calls,stop=stop,objective=value,objective_data_sse=data,
                 accepted=int(sum(r[4] for r in records)),max_residual=state.max_residual,
                 max_reciprocity=state.max_reciprocity,max_sv=float(np.linalg.norm(S,2)))
    return dict(x=x,S=S,pred=w,trace=np.asarray(records),trials=np.asarray(xs),gradient=g),receipt
def setup(work):
    global STATE
    t=perf_counter()
    pub=read(work/'public.npz')
    m=build_model(CONFIG,pub)
    hold=Holdouts(CONFIG,read(work/'prediction_geometry.npz'))
    STATE=(work,m,pub['prior'],pub['gamma'],hold,perf_counter()-t)
def fit(spec):
    work,model,P,gamma,hold,elapsed=STATE
    name=key(*spec)
    path=work/'predictions'/(name+'.npz')
    if path.exists():return dict(reused=True)
    scan=read(work/'scans'/(name+'.npz'))
    ids=scan['code_ids']
    result,row=invert(model,P,gamma[ids],scan['train'],scan['sigma'])
    staged=0
    if not row['fit_success']:
        # Same optimization path, deterministic, extended uniformly only if KKT is unresolved.
        staged=row['nfev']
        initial=row
        result,row=invert(model,P,gamma[ids],scan['train'],scan['sigma'],limit=1024)
        row['fit_s']+=initial['fit_s'];row['fit_cpu_s']+=initial['fit_cpu_s']
    t=perf_counter();c=process_time()
    h1,h2=hold.waves(result['x'].tobytes())
    row.update(predict_s=perf_counter()-t,predict_cpu_s=process_time()-c,setup_worker_s=elapsed,
               observation_id=name,recheck_trials=staged)
    write_npz(path,**result,h1=h1,h2=h2,receipt=json.dumps(row))
    return row
def execute(work,oracle=False,workers=2):
    start=perf_counter()
    if oracle:verify(work,False)
    (work/'predictions').mkdir(exist_ok=True)
    planned=list(jobs(oracle))
    np.random.default_rng(712122988).shuffle(planned)
    completed=[];failed=0
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(work,)) as pool:
        for n,row in enumerate(pool.map(fit,planned),start=1):
            if 'fit_success' not in row:continue
            completed.append(row)
            if not row['fit_success']:
                failed+=1
                progress('KKT not met '+repr(row))
            if n%20==0 or n==1:
                progress(f'{n}/{len(planned)} in {perf_counter()-start:.1f}s; median eval {np.median([r["nfev"] for r in completed])}; failed {failed}')
    if completed:
        write_json(work/('oracle_fit.json' if oracle else 'fit.json'),
                   dict(n=len(completed),n_fail=failed,workers=workers,solver_hash=hashfile(Path(__file__)),
                        wall_s=perf_counter()-start,utc=now()))
    seal(work,oracle)
if __name__=='__main__':execute(WORK if len(sys.argv)==1 else Path(sys.argv[1]),'--oracle' in sys.argv)
