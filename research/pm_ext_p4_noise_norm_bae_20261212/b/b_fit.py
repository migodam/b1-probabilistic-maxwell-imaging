"""B. Only signed-off legal training packets are used. Launch in a new Python process."""
from pathlib import Path
import json, os, sys, time
from time import perf_counter as wall, process_time as cpu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = Path(os.getenv("PM_B_OUT", str(ROOT / ".artifacts" / HERE.parent.name / "b")))
OUT.mkdir(exist_ok=True, parents=True)
for name in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(OUT/"mpl"))
sys.dont_write_bytecode = True
SOURCE = ROOT / "research/port_maxwell_full_audit_remediation_20261211"
sys.path.insert(0, str(SOURCE))
import e_closed75_average as E
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.linalg import solve_triangular, cho_solve
import inverse as inv
from network import load_transfer, passive_indices, upper, real_rows, upper_jac, load, z_to_s
from calibration import _matrix_basis, embedded, Chart
bridge = E.bridge
E.configure_canonical(True)
thread_limit = threadpool_limits(limits=1)
ARMS = {
    'switch_error_16': ('v8','thermal','restart','eta','phase','gamma','diag','fgls','joint'),
    'paired_16': ('v8','thermal','restart','eta','fgls'),
}
AMP = .005 / np.sqrt(3)
PHI = np.deg2rad(2.) / np.sqrt(3)
CAP = 12.
N = 216
I4 = np.eye(4)
TRI = np.triu_indices(4)
BAS = _matrix_basis(4,TRI)

def packet(case):
    assert case in ARMS
    return bridge._read_npz(E.packet_path(E.Case(case)))

def prepare_model():
    conf = E.read_contract()
    p = packet('switch_error_16')
    obj = E.make_model(conf['geometry'], geometry_config=conf['geometry_config'])
    model = bridge.EmptyCalibratedModel(obj,p['z_empty_fine']-p['z_empty_coarse'])
    assert model.shape == (6,6,6)
    assert p['target_raw'].shape == (6,20,4,4) and p['codes'].shape == (20,8)
    return conf, model

def path(case,arm,i,extra=False):
    return OUT / (('work_' if extra else 'fit_') + f'{case}_{arm}_{i}.npz')

def chart_jac(chart, loads):
    """Rows [all upper Re, all upper Im], columns [Re(a,q,k),Im(a,q,k)]."""
    d = chart.q + loads
    tr = np.linalg.solve(d, np.broadcast_to(chart.k.T,d.shape))
    left = tr.swapaxes(-1,-2)[:,None]
    q = -left @ BAS @ tr[:,None]
    k = np.eye(16).reshape(1,16,4,4) @ tr[:,None]
    a = np.broadcast_to(BAS,q.shape)
    z = np.concatenate((a,q,k+k.swapaxes(-1,-2)),axis=1)
    z = upper(z).swapaxes(1,2).reshape(-1,36)
    return np.block([[z.real,-z.imag],[z.imag,z.real]])

def y_at_plane(plane, q):
    u = 2*np.linalg.inv(I4+q)-I4
    return embedded(plane.off_board,u)-plane.anchor_admittance

def eta_factor(p, plane, q):
    jb = chart_jac(plane.chart,p['p_loads_declared'])/p['calibration_sigma_real']
    _,s,vt = np.linalg.svd(jb,full_matrices=False)
    assert s[-1] > 1.e-12*s[0] and s.size == 72
    jt = chart_jac(plane.chart, y_at_plane(plane,q))
    return (jt @ vt.T) / s, s

def corrected(g,codes,z):
    ix = np.arange(8)[None,:]*3+codes
    return g*np.exp(-1j*PHI*z[24:][ix])/(1.+AMP*z[:24][ix])

def gamma_jac(S,a,g,codes,plane,q,z=None):
    # Differentiating the hidden-port fixed point gives dS_active = B^T dGamma B.
    b = S[passive_indices(len(S),a)] @ load_transfer(S,a,g)
    ix = np.arange(8)[None,:]*3+codes
    coeff = np.eye(24)[ix]*(-g[...,None])
    dg = b.transpose(0,2,1)[:,:,:,None]*b[:,None,:,:]
    dq = dg.transpose(0,1,3,2) @ coeff[:,None,:,:]
    _,dj = plane.predict(q,dq)
    cplx = upper_jac(dj)
    denom = 1. if z is None else (1.+AMP*z[:24])
    return real_rows(np.concatenate((cplx*(AMP/denom), cplx*(1j*PHI)),axis=2))

def whitening(arm,sigma,eta,gamma):
    factors = {'eta':eta,'phase':gamma[:,24:],'gamma':gamma,'diag':np.c_[eta,gamma],
               'fgls':np.c_[eta,gamma],'joint':eta}
    if arm == 'restart':
        return lambda x:x/sigma
    U = factors[arm]
    if arm == 'diag':
        d = np.sqrt(np.sum(U*U,axis=1)+sigma**2)
        return lambda x: x / (d if x.ndim == 1 else d[:,None])
    L = np.linalg.cholesky(np.eye(U.shape[0])*sigma**2 + U @ U.T)
    return lambda x:solve_triangular(L,x,lower=True,check_finite=False)

def nonlinear(model,p,i,plane,g,sigma,material,W,t0,deadline):
    x0,low,hi,mu,R = material
    a,codes = p['active'],p['codes']
    target = inv._Waves(p['target_raw'][i],1.,4)
    L = np.block([[R,np.zeros((len(R),48))],[np.zeros((48,N)),np.eye(48)]])
    def evaluate(xz):
        x,z = xz[:N],xz[N:]
        gc = corrected(g,codes,z)
        assert np.max(abs(gc))<1
        S,dS = inv._scattering(model,x,True)
        q,dq = load(S,a,gc,dS)
        w,dw = plane.predict(q,dq)
        G = gamma_jac(S,a,gc,codes,plane,q,z)
        r = W(target.residual(w))
        j = W(np.c_[target.jacobian(dw),G])
        return inv._Evaluation(np.r_[r,L @ xz],np.vstack((j,L)),w,S,float(r@r))
    return inv._least_squares(evaluate,np.r_[x0,np.zeros(48)],t0,deadline,30,
              (np.r_[low,np.full(48,-np.sqrt(3))],np.r_[hi,np.full(48,np.sqrt(3))]),trace_material=N+48)

def run_one(model,case,i,arm,extra=False):
    p = packet(case)
    t0,c0 = wall(),cpu()
    budget = 1.e5 if extra else CAP
    if arm in ('v8','thermal'):
        if arm=='thermal':
            p['model_sigma_real'] = np.array(0.)
        out = bridge.fit_arm(model,p,i,"native_5plus1",max_nfev=45,max_seconds=budget)
        assert out['in_budget']
        vals = {k:out[k] for k in ('x','S','prediction')}
        info = {k:out[k] for k in ('calibration_seconds','nfev','stop','seconds','process_cpu_seconds',
             'fit_sigma_real','data_sse','prefix_fallback','prefix_replay_seconds','budget_overrun')}
        info.update(prefix_nfev=0,warmstop='none',calls=out['full_wave_material_tangent_calls'],
                    in_budget=True,trace=[[r['elapsed'],r['objective_sse'],r['accepted']] for r in out['trace']])
    else:
        plane,report = bridge._fit_native_plane(p,i)
        cal_s = wall()-t0
        sigma = float(np.hypot(p['target_sigma_real'],p['model_sigma_real']))
        a,g = p['active'],p['gamma_characterized'][i]
        mat = inv._material_problem(model,.12,(0.,4.),.75,.55)
        base = inv._Waves(p['target_raw'][i],sigma,4)
        raw = inv._Waves(p['target_raw'][i],1.,4)
        calls = 0
        def evaluator(target,W):
            def objective(S,dS):
                nonlocal calls
                calls+=1
                w,dw = plane.predict(*load(S,a,g,dS))
                return W(target.residual(w)),W(target.jacobian(dw)),w
            return objective
        deadline = t0+budget
        first = inv._solve_material(model,evaluator(base,lambda x:x),mat,t0,deadline,15)
        S0 = first.evaluation.scattering
        x0 = first.value
        start_cov = wall()
        q = load(S0,a,g)[0]
        eg,sv = eta_factor(p,plane,q)
        gg = gamma_jac(S0,a,g,p['codes'],plane,q)
        W = whitening(arm,sigma,eg,gg)
        cov_s = wall()-start_cov
        mat = (x0,*mat[1:])
        if arm=='joint':
            second = nonlinear(model,p,i,plane,g,sigma,mat,W,t0,deadline)
            calls += second.nfev
        else:
            second = inv._solve_material(model,evaluator(raw,W),mat,t0,deadline,30)
        tsolve = wall()-t0
        end = second.evaluation
        xz = second.value
        fallback = tsolve > budget
        re_s = 0.
        if fallback:
            valid = [r for r in second.trace if r['elapsed']<=budget and 'x' in r]
            first_ok = [r for r in first.trace if r['elapsed']<=budget and 'x' in r]
            if not (valid or first_ok):
                raise RuntimeError('No in-budget evaluation')
            xz = np.array(min(valid or first_ok,key=lambda r:r['objective_sse'])['x'])
            if arm=='joint' and len(xz)==N:
                xz = np.r_[xz,np.zeros(48)]
            t = wall()
            S = inv._scattering(model,xz[:N],False)[0]
            ge = corrected(g,p['codes'],xz[N:]) if arm=='joint' else g
            pred = plane.predict(load(S,a,ge)[0])[0]
            err = W(raw.residual(pred))
            end = inv._Evaluation(None,None,pred,S,float(err@err))
            re_s = wall()-t
        vals = dict(x=xz[:N],S=end.scattering,prediction=end.prediction,z=xz[N:],warm_x=x0,warm_S=S0,
                    jb_singular=sv)
        info = dict(calibration_seconds=cal_s,nfev=first.nfev+second.nfev,stop=second.stop,seconds=tsolve,
          process_cpu_seconds=cpu()-c0,fit_sigma_real=sigma,data_sse=end.data_sse,prefix_fallback=fallback,
          prefix_replay_seconds=re_s,budget_overrun=max(0.,tsolve-budget),prefix_nfev=first.nfev,
          warmstop=first.stop,calls=calls,in_budget=True,cov_seconds=cov_s,
          trace=[[r['elapsed'],r['objective_sse'],r['accepted']] for r in first.trace+second.trace])
    assert np.isfinite(vals['x']).all() and np.isfinite(vals['prediction']).all()
    info.update(case=case,arm=arm,i=i,object_id=str(p['objects'][i]),extra=extra)
    vals['receipt'] = json.dumps(bridge._py_value(info),allow_nan=False)
    bridge.save_npz(path(case,arm,i,extra),vals)
    print(case,i,arm,info['nfev'],round(info['seconds'],3),info['prefix_fallback'],flush=True)

def jobs():
    return [(case,i,arm) for case,arms in ARMS.items() for i in range(6) for arm in arms]

def read(case,i,arm,extra=False):
    val = bridge._read_npz(path(case,arm,i,extra))
    info = json.loads(val.pop('receipt').item())
    assert info['case']==case and info['i']==i and info['arm']==arm
    return val,info

def fit():
    if (OUT/'b_seal.json').exists():
        raise RuntimeError('Already sealed. Use a new PM_B_OUT for reruns.')
    t,c = wall(),cpu()
    conf,model = prepare_model()
    setup = wall()-t
    tasks = jobs()
    for k in np.random.default_rng(261212704).permutation(len(tasks)):
        case,i,arm = tasks[k]
        if not path(case,arm,i).exists():
            run_one(model,case,i,arm)
    for case,i,arm in tasks:
        _,info = read(case,i,arm)
        if info['prefix_fallback'] and not path(case,arm,i,True).exists():
            run_one(model,case,i,arm,True)
    print('training saved',wall()-t,cpu()-c,flush=True)
    bridge._write_json(OUT/'b_runtime.json',dict(setup_s=setup,fit_wall_s=wall()-t,
                     fit_cpu_s=cpu()-c,objects=conf['observation_ids']))

if __name__=='__main__':
    fit()
