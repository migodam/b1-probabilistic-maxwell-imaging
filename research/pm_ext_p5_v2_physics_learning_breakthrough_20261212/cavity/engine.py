"""Frozen raw Maxwell solver. All inputs are in legal.npz and contract.json."""
from pathlib import Path
import csv, itertools, json, os, platform, sys
from time import sleep,perf_counter as clock, process_time as cpu, time as epoch
for key in ('VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PARENT='port_maxwell_highq_parasitic_20261209'
DATA=Path(os.environ.get('P5_CAVITY_INPUT',ROOT/'.artifacts'/PARENT/'closed_modal'))
OUT=Path(os.environ.get('P5V2_CAVITY_OUTPUT',ROOT/'.artifacts'/HERE.parent.name/'cavity'))
sys.path.insert(0,str(ROOT/'research'/PARENT))
sys.path.insert(1,str(HERE.parent))
import numpy as np
import scipy
from scipy.linalg import cho_solve,cho_factor
from threadpoolctl import threadpool_limits
from window import ACTIVE,make_model,read_json,write_json
from network import load,z_to_s,upper
from inverse import _material_problem,_Waves
from acquire import save_npz,rms
from score_window import save_csv
from design import H2_FREQUENCY,loads
KEY='p4_k20_s75_r2_l1'
ARMS=('C','D','B')
IDS=[f'pmpc09_3d_{i+1:02}' for i in range(6)]
BUDGET=210.
SCHEDULE=tuple(itertools.permutations(ARMS))

def as_json(x):
    if isinstance(x,dict):return {k:as_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [as_json(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x

def audit(model,x,jac=False):
    z,dz=model.forward(x,jac=jac,audit=True)
    e=float(model.last_audit['relative_state_residual'])
    if not np.isfinite(e) or e>1e-5:
        raise ArithmeticError(f'Maxwell residual {e}')
    return z,dz,e

def physical(model,offset,waves,gamma,x):
    z,dz,e=audit(model,x,jac=True)
    s,ds=z_to_s(z+offset,dz)
    sv=float(np.linalg.norm(s,2))
    if not np.isfinite(sv) or sv>1+1e-8:
        raise ArithmeticError(f'passivity fail {sv}')
    y,dy=load(s,ACTIVE[4],gamma,ds)
    r=waves.residual(y)
    return dict(y=y,J=waves.jacobian(dy),r=r,sse=float(r@r),state=e,sv=sv)

def factor(H,b):
    return cho_solve(cho_factor(H,lower=True,check_finite=False),b,check_finite=False)

def bounded_qp(H,g,lo,hi):
    """Strictly convex box QP. Block active updates then feasible one-at-a-time fallback."""
    n=len(g)
    scale=max(np.max(np.abs(g)),1.)
    tol=1e-9*scale
    flags=np.zeros(n,dtype=np.int8)
    seen=set()
    d=np.zeros(n)
    classic=False
    def stats():
        grad=g+H@d
        res=np.where(d<=lo+1e-12,np.minimum(grad,0.),np.where(d>=hi-1e-12,np.maximum(grad,0.),grad))
        return grad,float(np.max(np.abs(res))),float(np.maximum(lo-d,d-hi).max(initial=0.))
    for it in range(12*n+1):
        label=flags.tobytes()
        if not classic and (label in seen or it>32):
            classic=True
            flags[:]=0
            d.fill(0.)
        seen.add(label)
        ai=flags!=0; fi=~ai
        candidate=np.where(flags<0,lo,hi)
        if fi.any():
            candidate[fi]=factor(H[np.ix_(fi,fi)],-g[fi]-H[np.ix_(fi,ai)]@candidate[ai])
        bad=fi & ((candidate<lo-1e-12)|(candidate>hi+1e-12))
        if bad.any():
            if classic:
                delta=candidate-d
                ratio=np.full(n,np.inf)
                ratio[bad]=(np.where(candidate<lo,lo,hi)[bad]-d[bad])/delta[bad]
                k=int(np.argmin(ratio))
                d=np.clip(d+np.clip(ratio[k],0.,1.)*delta,lo,hi)
                flags[k]=-1 if candidate[k]<lo[k] else 1
                d[k]=lo[k] if flags[k]<0 else hi[k]
            else:
                flags[bad]=np.where(candidate[bad]<lo[bad],-1,1)
            continue
        d=np.clip(candidate,lo,hi)
        grad,err,violation=stats()
        wrong=flags*grad
        if np.max(wrong)>tol:
            if classic:flags[np.argmax(wrong)]=0
            else:flags[wrong>tol]=0
            continue
        if err/scale<=1e-8 and violation<=1e-12:
            return d,dict(kkt_abs=err,kkt_rel=err/scale,kkt_scale=scale,box_violation=violation,
                          active=int(np.count_nonzero(flags)),iterations=it+1,classic=classic)
        break
    _,err,violation=stats()
    raise ArithmeticError(f'KKT fail {err/scale:.4g}, feasibility {violation:.4g}, it={it}')

def hessian(x,point,R,mu):
    J=point['J']
    data=J.T@J
    return data+mu*np.eye(len(x)),J.T@point['r'],np.diag(data)

def step(x,gram,grad,R,weights):
    P=R.T@(weights[:,None]*R)
    H=gram+P
    g=grad+P@x
    d,stat=bounded_qp(H,g,np.maximum(-x,-.8),np.minimum(4.-x,.8))
    return np.clip(x+d,0.,4.),stat

def weight_map(R,h):
    w=np.ones(len(R))
    w[len(h):]=1./np.sqrt(1.+(R[len(h):]@h)**2)
    return w

def merit(point,R,x,w):
    dx=R@x
    return float(point['sse']+w@(dx*dx))

def fit_one(model,offset,setup,idx,arm,setting,prior_factory):
    t0,c0=clock(),cpu()
    stop_at=t0+BUDGET-setup
    def elapsed():return clock()-t0+setup
    load0=os.getloadavg()[0]
    with np.load(DATA/'legal.npz',allow_pickle=False) as f:
        assert list(f['objects'])==IDS
        gamma=f[KEY+'_gamma']
        y=f[KEY+'_raw'][idx]
    sigma=float(np.hypot(setting['thermal_sigma'],setting['model_sigma']))
    waves=_Waves(y,sigma,4)
    x,lo,hi,_,R=_material_problem(model,.12,(0.,4.),.75,.55)
    n=len(x)
    assert n==216
    counters=dict(physical_s=0.,inr_s=0.,qp_s=0.,physics_evals=0,inr_calls=0,qp_calls=0)
    def phys(z):
        t=clock();q=physical(model,offset,waves,gamma,z)
        counters['physical_s']+=clock()-t
        counters['physics_evals']+=1
        return q
    now=clock()
    prior=prior_factory(n=6,upper=4.,device='cpu') if arm=='B' else None
    counters['inr_setup_s']=clock()-now if prior else 0.
    point=phys(x); rows=[]; quads=[]; networks=[]; candidates=[]; guides=[]
    if clock()>stop_at: raise TimeoutError('Initial Maxwell audit missed the deadline')
    tag=dict(object_id=IDS[idx],arm=arm)
    rows.append(dict(**tag,event='initial',iteration=0,accepted=True,late=False,sse=point['sse'],
                     state=point['state'],sv=point['sv'],seconds=elapsed()))
    candidates.append(x.copy())
    mu=24.;accepted=0;stalls=0;used_inr=0;used_edge=0;last_time=elapsed();stage='start'
    stop=None
    while stop is None:
        moved=False
        for attempt in range(8):
            if clock()>=stop_at:
                stop='wall_limit';break
            stage='physical_quadratic'
            t=clock()
            gram,grad,diag=hessian(x,point,R,mu)
            plain=np.ones(len(R))
            stamp=dict(**tag,iteration=accepted+1,attempt=attempt+1,mu=mu)
            z,s=step(x,gram,grad,R,plain)
            counters['qp_s']+=clock()-t;counters['qp_calls']+=1
            quads.append(dict(**stamp,kind='isotropic',seconds=elapsed(),**s))
            if clock()>=stop_at:
                stop='wall_limit';break
            if arm=='C':
                w=plain
                probes=[('isotropic',z)]
            else:
                h=z
                if prior:
                    stage='INR'
                    t=clock();h=prior.prox(z,diag);dt=clock()-t
                    counters['inr_s']+=dt;counters['inr_calls']+=1
                    networks.append(dict(**stamp,**prior.last,elapsed_s=elapsed(),full_call_s=dt))
                    guides.append(h.copy())
                    if clock()>=stop_at:
                        stop='wall_limit';break
                stage='edge_quadratic'
                t=clock()
                w=weight_map(R,h)
                first_kkt=s['kkt_abs']
                u,s=step(x,gram,grad,R,w)
                delta=u-z
                data_action=point['J']@delta
                prior_action=R@delta
                j_energy=float(data_action@data_action)
                h_energy=float(j_energy+mu*(delta@delta)+w@(prior_action**2))
                edge_drive=float(prior_action@((1-w)*(R@z)))
                kkt_error=float(np.linalg.norm(delta,1)*(first_kkt+s['kkt_abs']))
                s.update(guide_delta=float(np.linalg.norm(h-z)),correction=float(np.linalg.norm(delta)),
                         data_energy=j_energy,total_energy=h_energy,edge_drive=edge_drive,
                         kkt_bound=kkt_error,violation=h_energy-edge_drive-kkt_error)
                counters['qp_s']+=clock()-t;counters['qp_calls']+=1
                quads.append(dict(**stamp,kind='edge',seconds=elapsed(),**s))
                probes=[('edge',u),('fallback',z)]
            base=merit(point,R,x,w)
            for kind,v in probes:
                if clock()>=stop_at:
                    stop='wall_limit';break
                stage='audit_'+kind
                change=float(np.linalg.norm(v-x)/max(1.,np.linalg.norm(x)))
                q=phys(v)
                obj=merit(q,R,v,w)
                frac=float((point['sse']-q['sse'])/max(point['sse'],1e-30))
                when=elapsed()
                late=when>BUDGET
                ok=not late and q['sse']<point['sse'] and obj<base
                rows.append(dict(**stamp,event=kind,accepted=ok,late=late,seconds=when,sse=q['sse'],
                                 state=q['state'],sv=q['sv'],prior_avg=float(w[n:].mean()),
                                 merit=obj,base_merit=base,base_sse=point['sse'],relative_step=change,
                                 relative_sse_drop=frac,edge_displacement=float(np.linalg.norm(v-z))))
                candidates.append(v.copy())
                if late:
                    stop='wall_limit';break
                if ok:
                    point=q;x=v;accepted+=1;last_time=when;moved=True
                    used_inr+=int(kind=='edge' and arm=='B')
                    used_edge+=int(kind=='edge')
                    stalls=stalls+1 if frac<=1e-6 else 0
                    mu=max(mu*.5,1e-4)
                    if change<=1e-5:stop='relative_step'
                    elif stalls>=2:stop='two_small_sse_drops'
                    break
            if moved or stop is not None:break
            mu*=4.
        if not moved and stop is None:stop='no_descent_eight_dampings'
    total=elapsed()
    receipt=dict(**tag,stop=stop,stage=stage,accepted=accepted,used_inr=used_inr,used_edge=used_edge,
            rejected=sum(not r['accepted'] for r in rows),late=sum(r['late'] for r in rows),deadline_s=BUDGET,
            last_accept_s=last_time,fit_s=total,online_ex_setup_s=total-setup,overrun_s=max(total-BUDGET,0.),
            fit_cpu_ex_setup_s=cpu()-c0,fit_sse=point['sse'],fit_rms=rms(upper(point['y']-y)),
            max_fit_res=max(r['state'] for r in rows),max_sv=max(r['sv'] for r in rows),
            max_kkt_rel=max((q['kkt_rel'] for q in quads),default=0.),
            max_kkt_abs=max((q['kkt_abs'] for q in quads),default=0.),
            load_start=load0,load_end=os.getloadavg()[0],fit_combined_sigma=sigma,
            training_s=0.,extra_polish_s=0.,acquisition_s=setting['time_s'],**counters)
    return x,point['y'],receipt,rows,quads,networks,np.stack(candidates),np.asarray(guides)

def fit():
    import torch
    torch.set_num_threads(1)
    from implicit import ImplicitPrior
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'materials.json').exists():raise FileExistsError('Start with an empty output folder')
    start,p=clock(),cpu()
    g=read_json(DATA/'contract.json')
    assert g['geometry']=='closed_modal' and (g['coarse_n'],g['fine_n'])==(6,12)
    setting=g['conditions'][KEY]
    assert tuple(setting[k] for k in ('snr','na','k','ron','loss'))==(75,4,20,2.,1.)
    with np.load(DATA/'legal.npz',allow_pickle=False) as a:
        assert list(a['objects'])==g['observations']==IDS
        offset=a['z_empty_fine']-a['z_empty_coarse']
        axes=a['axes']
    model=make_model(g['geometry'],geometry_config=g['geometry_config'])
    assert np.allclose(np.stack(model.axes),axes)
    setup_s,setup_cpu=clock()-start,cpu()-p
    print('setup',setup_s,setup_cpu,flush=True)
    history=[];receipts=[];quads=[];networks=[]
    states=np.empty((6,3,216)); ys=np.empty((6,3,20,4,4),complex)
    pauses=0.
    for i,obj in enumerate(IDS):
        if i:
            t=clock()
            sleep(2.)
            if any(q['stop']=='wall_limit' for q in receipts[-3:]):
                print('Waiting for lower CPU load before next material',flush=True)
                while os.getloadavg()[0]>(os.cpu_count() or 1):sleep(60.)
            pauses+=clock()-t
        for arm in SCHEDULE[i]:
            j=ARMS.index(arm)
            try:
                result=fit_one(model,offset,setup_s,i,arm,setting,ImplicitPrior)
            except Exception as err:
                write_json(OUT/'solver_failure.json',dict(at=epoch(),object_id=obj,arm=arm,error=repr(err)))
                raise
            x,y,rec,trace,qp,net,path,guides=result
            states[i,j]=x;ys[i,j]=y
            history.extend(trace);receipts.append(rec);quads.extend(qp);networks.extend(net)
            save_npz(OUT/f'{obj}_{arm}.npz',dict(x=x,fit=y,probes=path,guides=guides,
                     trace_json=json.dumps(as_json([trace,qp,net,rec]),allow_nan=False)))
            print(obj,arm,rec['stop'],rec['accepted'],round(rec['fit_s'],3),rec['fit_sse'],rec['max_kkt_rel'],flush=True)
    assert np.isfinite(ys).all() and np.isfinite(states).all() and len(receipts)==18
    save_npz(OUT/'materials.npz',dict(x=states,fit=ys,ids=IDS,arms=ARMS,axes=axes))
    save_csv(HERE/'trajectory.csv',history);save_csv(HERE/'quadratics.csv',quads);save_csv(HERE/'inr.csv',networks)
    write_json(OUT/'materials.json',as_json(dict(complete=True,count=18,at_epoch_s=epoch(),ids=IDS,
            arms=ARMS,observation_key=KEY,fit_setup_s=setup_s,fit_setup_cpu=setup_cpu,
            platform=platform.platform(),inter_case_pause_s=pauses,fit_batch_s=clock()-start,fit_batch_cpu_s=cpu()-p,rows=receipts,
            python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=str(torch.__version__))))

if __name__=='__main__':
    with threadpool_limits(limits=1):fit()
