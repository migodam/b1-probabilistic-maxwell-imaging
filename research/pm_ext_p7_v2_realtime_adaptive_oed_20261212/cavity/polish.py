"""Uniform pre-score continuation of every unresolved terminal fit, with an exact local Hessian."""
from common import *
from terminal import TOL, evaluate, kkt, quadratic, inf
from network import gamma_to_z
from scipy.linalg import solve, eigvalsh

def free_indices(x,g):
    return np.flatnonzero(((x>0)|(g<0))&((x<4)|(g>0)))
def residual_hessian(model,x,active,gamma,residual,sigma):
    m=model.model
    # Include every nonzero voxel even when its bound blocks the Newton direction.
    use=np.union1d(np.flatnonzero(x),active)
    ind=(3*use[:,None]+np.arange(3)).ravel()
    inside=(3*np.searchsorted(use,active)[:,None]+np.arange(3)).ravel()
    pol=np.repeat(x[use],3)*m._beta
    G=m._g[np.ix_(ind,ind)]
    A=np.eye(len(G))-G*pol
    sol=solve(A,np.column_stack((m._b[ind],G[:,inside]*m._beta)),check_finite=False)
    e=sol[:,:12]
    z=m._feed+m._c[:,ind]@(pol[:,None]*e)+model.offset
    E=e[inside]
    bare=sol[inside,12:]
    s=z_to_s(z)[0]
    actual=E@((np.eye(12)-s)@load_transfer(s,ACTIVE4,gamma))
    impedance=np.ones((len(gamma),12),complex)
    impedance[:,np.setdiff1d(np.arange(12),ACTIVE4)]=gamma_to_z(gamma)
    schur=np.linalg.inv(z[None]+np.eye(12)[None]*impedance[:,None,:])
    b=-m.gain*m.voxel*m._beta
    U=np.triu(residual.conj())/sigma[:,None,None]**2
    W=U+U.swapaxes(1,2)
    out=np.zeros_like(bare.real)
    for e,w,t in zip(actual,W,schur):
        kernel=bare-b*(E@t@E.T)
        out+=(.5*b*(e@w@e.T)*kernel).real
    q=out.reshape(len(active),3,len(active),3).sum(axis=(1,3))
    return .5*(q+q.T)
def finish_one(model,P,gamma,y,sigma,parent,hold):
    t=perf_counter();cpu=process_time()
    state=Verified(model)
    x=parent['x']
    val,g,H,w,S,data=evaluate(state,x,P,gamma,y,sigma)
    before=json.loads(str(parent['receipt']))
    assert np.isclose(val,before['objective'],rtol=1e-10)
    steps=[];xs=[];fd=0.;shift=0.
    while state.calls<256 and kkt(x,g)>TOL:
        ids=free_indices(x,g)
        Q=H[np.ix_(ids,ids)]+residual_hessian(model,x,ids,gamma,w-y,sigma)
        if not steps:
            direction=np.zeros_like(x)
            direction[ids]=np.random.default_rng(1541).normal(size=len(ids))
            direction/=np.linalg.norm(direction)
            # Gradient check on the smooth extension of the objective away from the box.
            plus=evaluate(state,x+1e-5*direction,P,gamma,y,sigma)[1][ids]
            minus=evaluate(state,x-1e-5*direction,P,gamma,y,sigma)[1][ids]
            ref=(plus-minus)/(2.e-5)
            fd=float(np.linalg.norm(ref-Q@direction[ids])/np.linalg.norm(ref))
            assert fd<1e-5,fd
        shift=max(shift,.02-eigvalsh(Q,subset_by_index=[0,0],check_finite=False)[0],0.)
        z,inner=quadratic(Q+shift*np.eye(len(Q)),g[ids],x[ids])
        v=z-x[ids];slope=g[ids]@v
        if slope>=0:break
        accepted=False
        for j in range(12):
            scale=.5**j
            trial=x.copy()
            trial[ids]=z if j==0 else np.clip(x[ids]+scale*v,0,4)
            f,gg,h,ww,ss,dd=evaluate(state,trial,P,gamma,y,sigma)
            accepted=f<=val+1e-4*scale*slope
            steps.append([perf_counter()-t,f,dd,kkt(trial,gg),int(accepted),scale,inner,shift,inf(trial-x)])
            xs.append(trial)
            if accepted:
                x,val,g,H,w,S,data=trial,f,gg,h,ww,ss,dd
                shift=0.
                break
            if state.calls>=256:break
        if not accepted:shift=max(1.,10*shift)
    wall=perf_counter()-t;cost=process_time()-cpu
    ok=kkt(x,g)<=TOL
    t=perf_counter();cpu=process_time()
    h1,h2=hold.waves(x.tobytes())
    row=before.copy()
    row.update(predict_s=before['predict_s']+perf_counter()-t,predict_cpu_s=before['predict_cpu_s']+process_time()-cpu,
               fit_s=before['fit_s']+wall,fit_cpu_s=before['fit_cpu_s']+cost,
               nfev=before['nfev']+state.calls,accepted=before['accepted']+sum(r[4] for r in steps),
               stop='projected gradient after continuation' if ok else 'continuation stalled or capped',
               fit_success=ok,objective=val,objective_data_sse=data,kkt=kkt(x,g),
               max_residual=max(before['max_residual'],state.max_residual),
               max_reciprocity=max(before['max_reciprocity'],state.max_reciprocity),
               max_sv=float(np.linalg.norm(S,2)),before_continuation_kkt=before['kkt'],
               before_continuation_objective=before['objective'],continuation_nfev=state.calls,
               continuation_s=wall,hessian_FD_rel=fd)
    return dict(x=x,S=S,pred=w,h1=h1,h2=h2,trace=np.asarray(steps),trials=np.asarray(xs),
                gradient=g,receipt=json.dumps(row))
def final_path(work,name):
    extra=work/'continuation'/(name+'.npz')
    return extra if extra.exists() else work/'predictions'/(name+'.npz')
def completed_seal(work,oracle=True):
    base=verify(work,oracle)
    p=work/('complete_seal.json' if oracle else 'complete_online_seal.json')
    seal=json.loads(p.read_text())
    assert seal['jobs']==base['jobs']
    for name,h in seal['files'].items():
        assert hashfile(final_path(work,name))==h
    return seal
def finish(work,oracle):
    t=perf_counter()
    base=verify(work,oracle)
    if oracle:completed_seal(work,False)
    (work/'continuation').mkdir(exist_ok=True)
    data=read(work/'public.npz')
    model=hold=None
    for spec in jobs(oracle):
        name=key(*spec)
        dest=work/'continuation'/(name+'.npz')
        before=read(work/'predictions'/(name+'.npz'))
        if json.loads(str(before['receipt']))['fit_success'] or dest.exists():continue
        if model is None:
            model=build_model(CONFIG,data)
            hold=Holdouts(CONFIG,read(work/'prediction_geometry.npz'))
        scan=read(work/'scans'/(name+'.npz'))
        after=finish_one(model,data['prior'],data['gamma'][scan['code_ids']],scan['train'],scan['sigma'],before,hold)
        write_npz(dest,**after)
        progress(after['receipt'])
    hashes={name:hashfile(final_path(work,name)) for name in base['jobs']}
    receipt=dict(files=hashes,jobs=base['jobs'],initial_time=base['time'],time=now(),seconds=perf_counter()-t,
                 continuation_hash=hashfile(Path(__file__)),schedule=hashfile(HERE/'CONTINUATION_ZH.md'))
    target=work/('complete_seal.json' if oracle else 'complete_online_seal.json')
    if not target.exists():write_json(target,receipt)
    completed_seal(work,oracle)
    progress(f'completed {len(hashes)} predictions')
if __name__=='__main__':finish(WORK if len(sys.argv)==1 else Path(sys.argv[1]),'--oracle' in sys.argv)
