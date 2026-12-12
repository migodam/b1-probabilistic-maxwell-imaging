"""One frozen 3-D anchor and a raw-wave nonlinear descent test, with optional restoration."""
from pathlib import Path
import sys
here5=Path(__file__).resolve().parent
sys.path.insert(0,str(here5.parent/'native'))
from physical import *
store5=J/here5.name

def guide(kind,device):
    if kind=='self':return lambda v:v.copy()
    if kind=='phase':return prior('learned')
    assert kind in ('physics','geometry')
    from visible_prior.model import load
    return load(J/'visible_prior'/(kind+'.pt'),device)

def move(st,eng,x0,h,strength,success,reject,device):
    t=clock()
    if st.jac is None:
        st.jac=compressed(st,eng,device)
    G,r,check=st.jac
    linear=clock()-t
    x=st.x
    coef=(1.,.25,.0625)[min(success,2)]*4.**reject
    eta=strength*(eng.sigma/S70)**2
    w=eta/np.minimum(2.,np.sqrt(.15**2+x0**2))
    center=(h+coef*x)/(1.+coef)
    xt,ht,wt=[torch.as_tensor(a,device=device,dtype=torch.float64) for a in (x,center,w*(1.+coef))]
    radius=1./2**reject
    delta,diag=dual(G,r,xt,ht,wt,radius)
    slope=G@torch.as_tensor(delta,device=device)
    dot=float(slope@r)
    cost=float(slope@slope)
    y=np.clip(x+delta,0.,5.5)
    r0=float(st.r@st.r)
    meta=dict(**check,**diag,linear_s=linear,before=r0,factor=coef,radius=radius,lambda0=eta,
              slope=dot,d2=cost,predicted=r0+2.*dot+cost,step_norm=float(np.linalg.norm(delta)))
    if not (success or reject):
        raw=G@torch.as_tensor(h-x0,device=device)
        # Orthogonal wave rows stay unchanged at this first-order approximation.
        meta.update(anchor_linear_energy=float(raw@raw),anchor_cross=2*float(raw@r),
                    anchor_linear_loss=r0+float(raw@raw)+2*float(raw@r))
    proposal=state24(eng,y)
    best=proposal
    val=float(proposal.r@proposal.r)
    meta.update(audit=eng.audit[-1],provisional=val,
                nonlinear_remainder=val-meta['predicted'],repair_selected=False)
    if val>=(1.-1.e-11)*r0:
        t2=clock()
        G2,f,ac=compressed(proposal,eng,device)
        ell=clock()-t2
        yt=torch.as_tensor(y,device=device,dtype=torch.float64)
        dz,dk=dual(G2,f,yt,yt,torch.as_tensor(w,device=device,dtype=torch.float64),.5)
        repaired=state24(eng,np.clip(y+dz,0.,5.5))
        value=float(repaired.r@repaired.r)
        meta.update(corrected=value,repair=dk,repair_qr=ac,repair_audit=eng.audit[-1],
                    repair_linear_s=ell,repair_selected=bool(value<val),repair_s=clock()-t2,
                    repair_norm=float(np.linalg.norm(dz)))
        if value<val:
            val=value
            best=repaired
    accepted=bool(val<(1.-1.e-11)*r0)
    meta.update(accept=accepted,after=val,pde=best.pde,solve_s=clock()-t)
    return (best if accepted else st),meta

@torch.inference_mode()
def anchor_steps(eng,start,backend,fn,strength,count,all_points=False):
    assert 1<=count<=3
    eng.op=identity_volume;eng.checked=False
    t=clock();extra=0.;ph=eng.physics
    st=regrid(start,eng)
    x0=st.x.copy()
    mark=clock()
    h=np.array(fn(x0.copy()),dtype=np.float64,copy=True)
    learn=clock()-mark
    assert h.shape==x0.shape==(24**3,) and np.all(np.isfinite(h)) and h.min()>=0 and h.max()<=5.5
    history=[st.material.copy()]
    arr=dict(anchor=h)
    logs=[];end={};na=0;nr=0
    for k in range(1,count+1):
        old=st
        st,rec=move(old,eng,x0,h,strength,na,nr,backend)
        if rec['accept']:na+=1;nr=0
        else:nr+=1
        rec.update(trial=k,prior_s=learn if k==1 else 0.,mass=float(np.sum(h-x0)),
                   change=float(np.linalg.norm(h-x0)),seconds=clock()-t-extra)
        logs.append(rec);history.append(st.material.copy())
        if all_points or k==count:
            tag='u'+str(k);tick=clock()
            out,report=read_native(st,eng,backend)
            arr.update({tag+'_'+key:v for key,v in out.items()})
            end[tag]=dict(**report,fit=fit(st,eng.sigma),peak=float(st.x.max()),
                          mean_peak=float(out['x'].max()),accepts=na,physics_s=eng.physics-ph,
                          native_s=tick-t-extra)
            extra+=clock()-tick
    arr['native_history']=np.array(history)
    return arr,dict(endpoints=end,trials=logs,readouts_s=extra,elapsed=clock()-t,
         prior_s=learn,anchor_shift=float(np.linalg.norm(h-x0)),anchor_max=float(h.max()))
