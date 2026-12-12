"""Forward operator, tangent, conditional D and small discrete design checks. No labels."""
import numpy as np,itertools,time
from settings import EV, FIT_FREQS, POOL, ACTIVE_UPPER, UPPER, load_states,coded,write_json,RUN
from physics import Fixture
from simd import fast,source
from io_utils import relative,save
from oed import prior,basis,partials,gram,greedy,ld,nominal
from network import load,upper_jac
from scipy import __version__ as scipy_version
import sys,platform
def verify():
    rng=np.random.default_rng(718)
    t=time.perf_counter()
    state=[];models=[];rows=[]
    for f in FIT_FREQS:
        m=Fixture(12,f)
        models.append(m)
        p=m.points
        x=.1+1.25*(np.linalg.norm(p-[.1,-.05,.08],axis=1)<.36)
        v=(rng.normal(size=m._B.shape)+1j*rng.normal(size=m._B.shape)).astype(np.complex64)
        err=relative(fast(m,v),source(m,v))
        s0,ds0,_,_=m.evaluate(x,jac=True)
        m._apply_green=fast.__get__(m)
        s,ds,c,r=m.evaluate(x,jac=True)
        rhs=m._B
        pol=x.reshape(1,1,12,12,12)*m.alpha*c['fields']
        res_cpu=(m._norms(c['fields']-source(m,pol.astype(np.complex64))-rhs)/m._norms(rhs)).max()
        state.append((s,ds[UPPER],c,r))
        gam=load_states(POOL[:3],f)
        d=upper_jac(load(s,np.array([0,4,8,12]),gam,ds)[1])
        v0=coded(s,gam,derivative=True)[1]@ds[UPPER]
        q=basis()[:,13]*np.sqrt(1728)
        eps=.001
        a,b=[coded(m.evaluate(x+side*eps*q)[0],gam)[:,ACTIVE_UPPER[0],ACTIVE_UPPER[1]].reshape(-1)
             for side in (1,-1)]
        central=relative((a-b)/(2*eps),v0@q)
        row=dict(freq=f,fft_rel=err,s_rel=relative(s,s0),ds_rel=relative(ds,ds0),
                 independent_residual=res_cpu,internal_residual=r,
                 port_rel=relative(v0,d.reshape(-1,1728)),central_rel=central)
        print(row,flush=True)
        assert err<5e-7 and res_cpu<1e-5 and row['ds_rel']<1e-5 and central<.003 and row['port_rel']<.00001
        rows.append(row)
    save(EV/'operator_checks.csv',rows)
    start=sum(m.ledger['forward_solve_rhs'] for m in models)
    times=[]
    for n in (544,1024,2000):
        pool=(POOL if n==544 else np.array(list(dict.fromkeys(map(tuple,rng.integers(0,3,(n+100,12)))))[:n]))
        gamma=np.stack([load_states(pool,f) for f in FIT_FREQS])
        tic=time.perf_counter()
        j=partials(state,gamma)
        t1=time.perf_counter()
        g=j.transpose(0,2,1)@j
        t2=time.perf_counter()
        ids,C,D,vals=greedy(g,.00021,list(range(8)),4)
        t3=time.perf_counter()
        times.append(dict(n=n,material_j_s=t1-tic,gram_s=t2-t1,select_s=t3-t2,
                     extra_rhs=sum(m.ledger['forward_solve_rhs'] for m in models)-start))
        assert times[-1]['extra_rhs']==0
        if n==544:
            toy=g[:10].copy()
            stats=dict(
                d_sum_error=abs(float(ld(C)-ld(D)-sum(vals))),
                d_min_step=min(vals),prior_orthogonal_error=np.linalg.norm(basis().T@basis()-np.eye(64)))
    save(EV/'batch_check.csv',times)
    sg=.00021
    best,_,_,vg=greedy(toy,sg,[],4)
    def val(a):
        return ld(prior()+toy[list(a)].sum(axis=0)/sg**2)-ld(prior())
    v={a:val(a) for n in range(11) for a in itertools.combinations(range(10),n)}
    dd=[];mono=[]
    for a,y in v.items():
        left=[k for k in range(10) if k not in a]
        def add(*b):return v[tuple(sorted(a+b))]
        mono.extend([add(i)-y for i in left])
        dd.extend([add(i)+add(j)-y-add(i,j) for i,j in itertools.combinations(left,2)])
    opt=max(value for key,value in v.items() if len(key)==4)
    stats.update(exact_best=opt,greedy_val=sum(vg),greedy_indices=best,
                 greedy_ratio=sum(vg)/opt,min_diminishing_gap=min(dd),min_gain=min(mono),
                 pairs=len(dd),marginals=len(mono),elapsed=time.perf_counter()-t,
                 python=sys.version.split()[0],numpy=np.__version__,scipy=scipy_version,system=platform.system(),
                 machine=platform.machine())
    assert min(dd)>-1e-9 and min(mono)>-1e-9 and stats['greedy_ratio']>1-1/np.e
    write_json(EV/'math_checks.json',stats)
if __name__=='__main__':verify()
