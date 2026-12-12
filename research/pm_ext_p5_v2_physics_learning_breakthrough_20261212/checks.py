"""Linearization, receiver reuse, symmetry, calibration and exact-solve diagnostics on legal development data."""
from ports import *
from lift import audit_lift
from itertools import permutations,product
def rf_cases():
    cases=[]
    for p in sorted((J/'data'/'val').glob('*.npz')):
        with np.load(p) as src:
            y=src['y'];s=float(src['sigma'])
        cal,wt,info=rf.replay(y,design()[1])
        q=quant(cal)
        steps=np.concatenate((y.real.ravel(),y.imag.ravel()))/Q
        margin=float(Q*np.min(abs(steps-np.floor(steps)-.5)))
        cases.append(dict(case=p.stem,**info,margin=margin,certified=bool(margin>info['max_abs']),
          identical=bool(np.array_equal(q,quant(y))),rms_sigma=float(np.sqrt(np.mean(abs(q-y)**2)/2)/s)))
    return cases
def exact_box():
    from lm import boxqp
    gen=np.random.default_rng(1182)
    H=gen.standard_normal((160,160))
    H=H.T@H+4*np.eye(160)
    b=H@gen.uniform(-.8,6.,160)
    db=gen.standard_normal(160)*1e-7
    u,us=boxqp(H,b,np.zeros_like(b))
    v,vs=boxqp(H,b+db,np.zeros_like(b))
    def stationarity(u,b):
        g=H@u-b
        g[(u==0)&(g>=0)]=0.
        g[(u==5.5)&(g<=0)]=0.
        return float(np.linalg.norm(g))
    rem=stationarity(u,b)+stationarity(v,b+db)
    return dict(kkt_cold=us['kkt'],kkt_shifted=vs['kkt'],defect=rem,
                delta=float(np.linalg.norm(u-v)),bound=float((np.linalg.norm(db)+rem)/4.))
def algebra():
    results=dict(lift=audit_lift(),gl96=rf.gl_audit(),box=exact_box())
    print(results,flush=True)
    return results
def prior_check(weights):
    from prior import propose,load_net
    n=load_net(weights,'cpu')
    with np.load(J/'data/val/0002.npz') as f:
        a=bps(f['y'])
    u=initial(a)
    records=[]
    for mode in (False,True):
        def nn(z,h):return propose(n,z,h if mode else None)[0]
        ref=nn(a,u)
        for perm in permutations(range(3)):
            for flip in product((-1,1),repeat=3):
                def tr(v):
                    return v.transpose(perm)[tuple(slice(None,None,s) for s in flip)].copy()
                test=nn(np.stack([tr(v) for v in a]),tr(u))
                records.append(dict(mode='prox' if mode else 'first',permutation=str(perm),flip=str(flip),rel=rel(test,tr(ref))))
    write_csv(E/'group.csv',records)
    return dict(count=len(records),max_rel=max(r['rel'] for r in records))
def field_check(backend='mps'):
    from inversion import Engine,predict
    from lm import readout
    from contract import ACTIVE
    rng=np.random.default_rng(5121221)
    with np.load(J/'data/val/0004.npz') as src:
        x=.1+.38*src['x12'].ravel()
        y=quant(src['y'])
        sigma=float(src['sigma'])
    model=Engine(y,sigma,backend)
    st=model.state(x)
    arr,times=predict(st,model,backend)
    independently,ti=readout(st.material,backend)
    before=model.nfwd
    v=rng.uniform(-1.,1.,NV)
    w=rng.standard_normal(NC)
    Jv=st.jac@v
    g=st.jac.T@w
    dual=abs(w@Jv-v@g)/(np.linalg.norm(w)*np.linalg.norm(Jv))
    forward=model.nfwd-before
    fds=[]
    for h in (3.e-3,1.e-3):
        plus=model.state(x+h*v)
        minus=model.state(x-h*v)
        fds.append(dict(h=h,rel=rel((plus.r-minus.r)/(2*h),Jv)))
    checks=[]
    for i,b in enumerate(st.records):
        s=model.model[i]._terminal(b['impedance'],None)[0]
        load=np.zeros((24,16),complex)
        load[:,np.setdiff1d(np.arange(16),ACTIVE)]=design()[0][i]
        inp=np.eye(16)[:,ACTIVE]
        drive=np.linalg.solve(np.eye(16)-load[:,:,None]*s,np.broadcast_to(inp,(24,16,4)))
        checks.append(rel((s@drive)[:,ACTIVE],arr['fit'][i]))
    return dict(full_schur=max(checks),dir_diffs=fds,dual=float(dual),incremental_solves=forward,
                reuse_h1=rel(arr['h1'],independently['h1']),reuse_h2=rel(arr['h2'],independently['h2']),
                readout16=times,readout18=ti,solver=backend)
if __name__=='__main__':
    if sys.argv[1]=='algebra':
        write_json(E/'algebra.json',algebra())
    else:
        start=clock()
        info=algebra()
        write_csv(E/'validation_rf.csv',rf_cases())
        info['group']=prior_check(J/'models'/sys.argv[1]/'current.pt')
        info['fields']=field_check(sys.argv[2])
        info['elapsed_s']=clock()-start
        write_json(E/'checks.json',info)
