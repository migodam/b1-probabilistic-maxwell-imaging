"""Sealed online estimates. No target identities inside solver, no access to held waves."""
from lm import *
from prior import propose,load_net
import torch,copy
from physics import _port_modes
from dataclasses import asdict
from scipy.special import expit
from scipy.ndimage import gaussian_filter

@lru_cache(None)
def probes(m):
    """Two additional receivers, without changing the driven system or re-solving."""
    probe=copy.copy(m)
    probe.ports=18
    probe.port_points,probe.port_polarizations=_port_modes(True)
    z=probe._background_impedance(probe.k**3/(6*np.pi))
    probe.ports=2
    probe.port_points=probe.port_points[-2:]
    probe.port_polarizations=probe.port_polarizations[-2:]
    return z[16:,:16],probe._make_incident().reshape(2,-1)
@lru_cache(None)
def last_band(n,backend):
    factory=type(models(n,False,backend)[0])
    return factory(n,FREQUENCIES[4],fine=n==24,held=False)
def predict(st,eng,backend):
    start=clock()
    gamma=design()[0]
    fit=[];h1=[]
    for i,(m,b) in enumerate(zip(eng.model,st.records)):
        z0,receiver=probes(m)
        if b is None:
            assert not st.x.any()
            z=m._Z0;zc=z0
        else:
            assert np.array_equal(st.material.ravel(),b['x'])
            z=b['impedance']
            pol=(m.alpha*b['x']*b['fields'].reshape(16,3,-1)).reshape(16,-1)
            zc=z0+m.port_factor*receiver@pol.T
        zinv=np.linalg.solve(np.eye(16)+z,np.eye(16))
        s=np.zeros((18,18),complex)
        s[:16,:16]=np.eye(16)-2*zinv
        s[16:,:16]=zc@zinv
        fit.append(coded(s[:16,:16],gamma[i]))
        h1.append(held_probe_response(s,gamma[i]))
    hmodel=last_band(st.material.shape[0],backend)
    before=hmodel.ledger['green_apply_rhs']
    s,_,buf,err=hmodel.evaluate(st.material.ravel())
    if not np.isfinite(err) or err>1e-5:raise ArithmeticError('H2 PDE failure')
    fit=np.array(fit)
    check=float(np.linalg.norm(data_vec(fit-eng.y)-st.r))
    assert check<1.e-6
    return dict(x=st.x.reshape(12,12,12),material=st.material,h1=np.array(h1),h2=coded(s,gamma[4]),fit=fit),dict(
         forecast_s=clock()-start,forecast_rhs=hmodel.ledger['green_apply_rhs']-before,
         readout_error=max(float(err),st.pde),fit_replay_diff=check)
@dataclass(frozen=True)
class Policy:
    layers:int=6
    coarse:int=11
    fine:int=4
    slope:float=.219
    prior_strength:float=1.
    fine_smooth:float=2.
    max_trials:int=3
    whiten:bool=True
    guide_steps:int=6
    smooth:float=1.
    alarm:float=2.5
    box_radius:float=0.
def solve(y,sigma,arm,net,backend,cfg,detail=False):
    """A, CAL and RAW run the same optimizer from scratch. One case, one noise level."""
    start=clock();pstart=cpu()
    use=arm!='C'
    assert not use or net is not None
    feed,meta=frontend(y,arm)
    q0=clock()
    z=bps(feed,already_rounded=True)
    u=initial(z)
    if use:
        seed,logits,amp=propose(net,z)
        seed=np.clip(seed-.024,0.,5.5)
        conf=expit(logits)
    else:seed=u
    cost=dict(bps_net_s=clock()-q0,prox_s=0.,qp_s=0.,layer_s=0.,refine_s=0.,fine_s=0.)
    eng=Engine(feed,sigma,backend)
    engines=[eng]
    st=eng.state(np.zeros(NV))
    history=[st.x.copy()]
    log=[];reports={};arrays={};inner=[]
    read_s=0.;read_cpu=0.
    def save(tag):
        nonlocal read_s,read_cpu
        tcost=clock()-start-read_s
        ctime=cpu()-pstart-read_cpu
        q=clock();cp=cpu()
        arr,report=predict(st,eng,backend)
        for k,v in arr.items():arrays[tag+'_'+k]=v.copy()
        read_s+=clock()-q;read_cpu+=cpu()-cp
        reports[tag]=dict(**cost,**report,online_s=tcost,charged_s=tcost+report['forecast_s'],
          charged_cpu_s=ctime+cpu()-cp,state_calls=sum(e.nfwd for e in engines),green_rhs=sum(e.ngreen for e in engines),
          lu_bands=sum(e.direct for e in engines),cpu_fallback_columns=sum(e.cpu_fallback for e in engines),
          forward_s=sum(e.physics for e in engines),schur_jac_s=sum(e.tangent for e in engines),
          accepted=sum(int(r['accept']) for r in log if r['kind']!='transport'),peak=float(st.x.max()),
          fit_sigma=float(np.linalg.norm(st.r)/NC**.5*S70/sigma),grid=st.material.shape[0])
        reports[tag]['alert']=bool(reports[tag]['fit_sigma']>cfg.alarm or reports[tag]['peak']>=5.49)
    def event(test,k,kind,scale,stats,ok,old,trial):
        record=dict(step=k,kind=kind,trial=trial,scale=scale,**stats,
            loss=float(test.r@test.r),before=float(old.r@old.r),pde=test.pde,peak=float(test.x.max()),
            fit=float(np.linalg.norm(test.r)/NC**.5*S70/sigma),accept=bool(ok),time=clock()-start-read_s)
        log.append(record)
        if detail:print(k,kind,trial,round(scale,3),round(record['fit'],3),bool(ok),round(record['time'],2),flush=True)
    # Debiased current proposal, subject to the complete four-frequency raw-wave audit.
    for j in range(3):
        scale=(1.,.55,.23)[j]
        cand=eng.state(np.clip(seed.ravel()*scale,0.,5.5))
        good=cand.r@cand.r<st.r@st.r
        event(cand,1,'seed',scale,{},good,st,j)
        if good:st=cand;break
    history.append(st.x.copy())
    cost['layer_s']=clock()-start
    save('seed')
    for k in range(2,cfg.coarse+cfg.fine+1):
        t0=clock()
        fine=k>cfg.coarse
        if k==cfg.coarse+1:
            eng=Engine(feed,sigma,backend,cfg.slope)
            engines.append(eng)
            lifted=eng.state(st.x)
            event(lifted,k,'transport',1.,{},True,st,0)
            st=lifted
        idx=min(k-2,9)
        nb=4 if fine else (1,2,2,3,3,4,4,4,4,4)[idx]
        eq=0. if fine or not cfg.whiten else (.94,.91,.82,.72,.52,.35,.16,.0,.0,.0)[idx]
        slope_i=k-cfg.coarse
        damp=(1.8 if slope_i==1 else .85) if fine else (25.,18.,11.,7.,4.,2.5,1.5,1.,.65,.55)[idx]
        smooth=cfg.smooth*(cfg.fine_smooth if fine else (27.,20.,15.,11.,8.,6.,5.,4.,3.5,3.5)[idx])
        mass=(.13 if fine else .23 if k>6 else 1.15)
        tv=2.0 if fine else (0. if k<5 else 1.15)
        prior=None;weight=0.
        if arm in ('A','CAL','RAW') and k<=cfg.guide_steps:
            t=clock()
            pp,_,_=propose(net,z,st.x)
            # Adaptive precision only where the independent network is informative.
            prior=np.clip(.57*pp+.43*seed,0,5.5)
            weight=cfg.prior_strength*(26.,18.,11.,5.,2.,1.5,.8,.4,.2,.1)[idx]*(1.35-.7*conf.ravel())
            cost['prox_s']+=clock()-t
        for attempt in range(cfg.max_trials):
            if attempt:
                nb=4;eq=0.;damp*=5.;weight=0.
            radius=cfg.box_radius if fine else 0.
            v,info=direction(st,nb,damp,smooth,mass,sigma,prior,weight,tv,eq,radius)
            cost['qp_s']+=info['qp_s']
            scale=1. if radius else min(1.,(1.65 if k<7 else .90)/max(np.linalg.norm(v,np.inf),1.e-15))
            skip=info['alpha']<=.001 and attempt+1<cfg.max_trials
            inner.append(dict(**info,step=k,trial=attempt,skipped=bool(skip)))
            if skip:continue
            if attempt:scale=min(scale,info['alpha']*(.7 if attempt==1 else .28))
            nxt=eng.state(np.clip(st.x+scale*v,0.,5.5))
            good=nxt.r@nxt.r<(1-1e-11)*(st.r@st.r)
            event(nxt,k,'fine' if fine else 'layer' if k<=cfg.layers else 'lm',float(scale),info,good,st,attempt)
            if good:st=nxt;break
        history.append(st.x.copy())
        if k<=cfg.layers:cost['layer_s']+=clock()-t0
        elif fine:cost['fine_s']+=clock()-t0
        else:cost['refine_s']+=clock()-t0
        if k==cfg.layers:save('six')
        if k==cfg.coarse:save('coarse')
        if k==cfg.coarse+cfg.fine and fine:save('fine')
    arrays['history']=np.array(history)
    arrays['input']=feed
    return arrays,dict(policy=asdict(cfg),arm=arm,sigma=float(sigma),frontend=meta,endpoints=reports,steps=log,
           quadratics=inner,audit=[e.audit for e in engines],backend=backend,job_s=clock()-start,job_cpu=cpu()-pstart)
