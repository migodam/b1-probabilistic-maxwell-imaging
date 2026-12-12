"""Full vector waves in a true 24-grid material chart. No observations beyond the fit band."""
import sys
from pathlib import Path
xdir=Path(__file__).resolve().parent
sys.path.insert(0,str(xdir.parent/'refinement'))
from solver import *
from phase_prior.guide import make
from dataclasses import replace
from types import SimpleNamespace
store=J/xdir.name

def identity_volume(x):
    return SimpleNamespace(material=x.reshape(24,24,24),mean_err=0.)

def prior(kind):
    if kind=='identity':return lambda x:x.copy()
    if kind=='linear':
        # No learned layer is evaluated or loaded. Supply the two pre-training constants only.
        from io import BytesIO
        f=BytesIO()
        np.savez(f,version=1,eps=.06,gate=.044,a=np.zeros((27,0)),b=np.zeros(0),c=np.zeros((0,0)),d=np.zeros(0),e=np.zeros(0))
        f.seek(0)
        return make(f,'linear')
    return make(J/'cell/model.npz',kind)

def state24(engine,z):
    return engine.state(z.ravel())

def read_native(st,eng,backend):
    # predict uses the material for physics, x for a separate 12-grid export only.
    return predict(replace(st,x=mean12(st.material).ravel()),eng,backend)

def compressed(st,eng,device):
    """Remove only wave-space rows orthogonal to every linearized material change."""
    rows=[];b=[];orth=0.;err=0.;defect=0.
    for i,(m,record) in enumerate(zip(eng.model,st.records)):
        inv=np.linalg.solve(np.eye(16)+record['impedance'],np.eye(16))
        w=torch.as_tensor(record['fields'].reshape(16,-1),device=device,dtype=torch.complex128)
        mat=torch.as_tensor(inv,device=device)
        left=(mat@w).reshape(16,3,-1)
        right=(mat.T@w).reshape(16,3,-1)
        open_t=torch.cat([(left[j]*right[j:]).sum(1) for j in range(16)])
        open_t*=2.*m.port_factor*m.alpha
        _,net=coded(st.scattering[i],design()[0][i],derivative=True)
        Q,R=np.linalg.qr(net,mode='reduced')
        err=max(err,rel(Q@R,net))
        block=st.r[480*i:480*(i+1)]
        cur=block[:240]+1j*block[240:]
        proj=Q.conj().T@cur
        orth+=float(np.linalg.norm(cur-Q@proj)**2)
        B=(torch.as_tensor(R,device=device)@open_t)/S70
        # One exact material probe tests both the reciprocal state contraction and row reduction.
        if not eng.checked:
            v=np.cos(np.arange(24**3)*.618+1.)
            wcpu=record['fields'].reshape(16,-1).astype(complex)
            dZ=m.port_factor*m.alpha*(wcpu@(wcpu*v.reshape(1,1,-1).repeat(3,axis=1).reshape(1,-1)).T)
            dS=2*inv@dZ@inv
            dx=net@dS[UPPER]/S70
            reduced=(B@torch.as_tensor(v,device=device,dtype=torch.complex128)).cpu().numpy()
            defect=max(defect,rel(Q@reduced,dx))
        rows.extend((B.real,B.imag));b.extend((proj.real,proj.imag))
    eng.checked=True
    G=torch.cat(rows).contiguous()
    r=torch.as_tensor(np.concatenate(b),device=device)
    balance=abs(float(r@r)+orth-float(st.r@st.r))/max(1.,float(st.r@st.r))
    assert max(err,defect,balance)<2.e-10
    return G,r,dict(probe=defect,qr=err,orth=orth,norm_error=balance)

def dual(G,r,x,h,tau,radius,maxit=11):
    """Solve the strictly convex local box problem in its 1088-dimensional dual."""
    t=clock();c=r-G@x
    lo=(x-radius).clamp_min(0.)
    hi=(x+radius).clamp_max(5.5)
    def evaluate(p):
        v=tau*h-G.T@p
        q=torch.clamp(v/tau,min=lo,max=hi)
        g=p-c-G@q
        score=(.5*p-c)@p+(v-.5*tau*q)@q
        return q,g,score
    def newton(g,active):
        a=G[:,active]*torch.rsqrt(tau[active])
        H=a@a.T
        H.diagonal().add_(1)
        v=torch.cholesky_solve(-g[:,None],torch.linalg.cholesky(H)).ravel()
        return v
    p=r+G@(h-x)
    p=newton(-p,torch.ones_like(x,dtype=torch.bool))
    q,g,score=evaluate(p)
    best=x.clone()
    def objective(q):
        b=r+G@(q-x)
        t=q-h
        return .5*(b@b+(tau*t)@t)
    initial=objective(x)
    bestval=initial
    count=0
    for i in range(maxit+1):
        val=objective(q)
        if val<bestval:best,bestval=q,val
        if g.abs().amax()<5.e-8 or i==maxit:break
        d=newton(g,(q>lo)&(q<hi))
        slope=g@d
        alpha=1.
        for _ in range(21):
            step=p+alpha*d
            qt,gt,val=evaluate(step)
            count+=1
            if val<=score+1.e-4*alpha*slope+2.e-10 or gt.abs().amax()<5e-8:
                p,q,g,score=step,qt,gt,val
                break
            alpha*=.5
        else:break
    u=best
    residual=r+G@(u-x)
    grad=G.T@residual+tau*(u-h)
    kkt=float((u-torch.clamp(u-grad/tau,min=lo,max=hi)).abs().amax())
    gap=float((bestval+score-.5*(h*tau)@h)/initial.clamp_min(1.e-12))
    v=(u-x).cpu().numpy()
    assert np.isfinite(v).all() and gap>-1.e-7
    return v,dict(newton=i,search=count,dual=float(g.abs().amax()),proj_kkt=kkt,
        relative_gap=gap,before_q=float(initial),after_q=float(bestval),dual_s=clock()-t,
        free=int(((u>lo)&(u<hi)).sum()))

def shift(st,eng,guide,strength,rejections,step,device):
    info={}
    begin=clock()
    x=st.x
    m=guide(x)
    info.update(prior_s=clock()-begin,mass=abs(float((m-x).sum())),change=float(np.linalg.norm(m-x)))
    assert m.shape==x.shape and m.min()>=-1.e-11 and m.max()<=5.5+1.e-11 and info['mass']<1.e-8
    if st.jac is None:
        start=clock()
        st.jac=compressed(st,eng,device)
        info['linear_s']=clock()-start
    else:info['linear_s']=0.
    G,r,audit=st.jac
    eta=(eng.sigma/S70)**2
    lam=strength*eta
    factor=(1.,.45,.25)[min(step,2)]*4.**min(rejections,4)
    center=(m+factor*x)/(1.+factor)
    # Local scale from the UNCHANGED incoming material only, shared among controls.
    density=np.sqrt(.05**2+x**2)
    tau=lam*(1.+factor)/np.minimum(2.,density)
    radius=.80/2.**min(rejections,4)
    xt,ht,wt=(torch.as_tensor(a,device=device,dtype=torch.float64) for a in (x,center,tau))
    v,diag=dual(G,r,xt,ht,wt,radius)
    u=G@torch.as_tensor(v,device=device)
    slope=float(u@r);length=float(u@u)
    alpha=float(np.clip(-slope/max(length,1.e-30),0.,1.))
    info.update(**audit,**diag,alpha=alpha,lambda0=lam,factor=factor,radius=radius,
        slope=slope,d2=length,step_norm=float(np.linalg.norm(v)),solve_s=clock()-begin)
    return v,info

def regrid(st,eng):
    s=replace(st,x=st.material.ravel().copy(),jac=None)
    s.scattering=st.scattering
    return s

@torch.inference_mode()
def refine(eng,start,backend,guide,strength,count,*,all_points=False,curvature=0.):
    assert backend in ('cpu','cuda')
    eng.op=identity_volume
    eng.checked=False
    st=regrid(start,eng)
    begin=clock();extra=0.;t0=eng.physics
    steps=[];arr={};endpoints={}
    history=[st.material.copy()]
    accepts,rej=0,0
    for i in range(1,count+1):
        v,log=shift(st,eng,guide,strength,rej,accepts,backend)
        alpha=1. if curvature else log['alpha']
        r0=float(st.r@st.r)
        z=np.clip(st.x+alpha*v,0.,5.5)
        if alpha>1.e-8 and np.any(z!=st.x):
            test=state24(eng,z)
            r1=float(test.r@test.r)
            step_audit=eng.audit[-1]
            if curvature:
                ts=clock()
                G,f,audit=compressed(test,eng,backend)
                l=clock()-ts
                zz=torch.as_tensor(z,dtype=torch.float64,device=backend)
                tau=(curvature*log['lambda0'])*torch.rsqrt(.05**2+zz**2).clamp_min(.50)
                dz,meta=dual(G,f,zz,zz,tau,.4)
                del G,f,zz,tau
                repaired=state24(eng,np.clip(z+dz,0.,5.5))
                r2=float(repaired.r@repaired.r)
                log.update(provisional=r1,corrected=r2,corrected_pde=repaired.pde,repair=meta,repair_audit=eng.audit[-1],
                       repair_s=clock()-ts,repair_linear_s=l,repair_norm=float(np.linalg.norm(dz)),
                       repair_selected=bool(r2<r1),repair_qr=audit)
                if r2<r1:test,r1=repaired,r2
            ok=r1<(1.-1.e-11)*r0
        else:
            test=st;r1=r0;ok=False;step_audit=None
        log.update(trial=i,before=r0,after=r1,accept=bool(ok),pde=test.pde,scale=alpha,audit=step_audit,
                   seconds=clock()-begin-extra)
        if ok:st=test;accepts+=1;rej=0
        else:rej+=1
        steps.append(log)
        history.append(st.material.copy())
        if all_points or i==count:
            key='u'+str(i)
            tick=clock()
            pred,rd=read_native(st,eng,backend)
            arr.update({key+'_'+k:v for k,v in pred.items()})
            endpoints[key]=dict(**rd,fit=fit(st,eng.sigma),peak=float(st.x.max()),
                mean_peak=float(pred['x'].max()),accepts=accepts,physics_s=eng.physics-t0,
                native_s=tick-begin-extra)
            extra+=clock()-tick
    arr.update(native_history=np.stack(history))
    return arr,dict(endpoints=endpoints,trials=steps,readouts_s=extra,elapsed=clock()-begin)
