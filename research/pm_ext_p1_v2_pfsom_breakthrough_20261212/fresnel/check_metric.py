"""Tests of the restricted Schur formula and geometry-only scoring operators."""
import numpy as np
from fresnel_dbim import FresnelPorts
from profile_metric import (prior_parts,pieces,update_parts,restricted_variance,
                            factor_split,project_rows,Split,Flip,Edge,Root,
                            dct_prior,material_basis,dct_rows,variance_gates)


def test(cal, keys):
    # Synthetic field test uses only scanner directions from the training packet.
    n,q=4,2
    pp = FresnelPorts(cal.geometry(n,.16),keys[:73],np,np.complex128)
    T,R = pp.tx_incident,pp.rx_incident
    ridge,smoothness=5.e-5,.001
    d,B,P,idx,c = prior_parts(np,n,q,ridge,smoothness)
    scale = abs(pp.rx_scale)**2
    update_parts(np,d,B,T,R,pp,scale,q,lambda:None)
    V,A,details=restricted_variance(np,d,B,P,idx,c)
    eye = np.eye(n**3)
    cols = [pp.jv(T,R,v.reshape((n,)*3)) for v in eye]
    K = np.stack(cols,axis=1)
    gru = (K.conj().T@K).real
    z = eye.reshape((n,n,n,-1))
    for axis in range(3):
        zz = np.diff(z,axis=axis).reshape(-1,n**3)
        gru += smoothness/n**3*(zz.T@zz)
    gru += ridge/n**3*eye
    ref = []
    for i in range(len(V)):
        U = np.column_stack([P,eye[:,i]])
        ref.append(U[i]@np.linalg.solve(U.T@gru@U,U[i]))
    def rel(x,y):
        return float(np.linalg.norm(x-y)/np.linalg.norm(y))
    errors=dict(diag=rel(d,np.diag(gru)),hp=rel(B,gru@P),
                restricted=rel(V,ref),gram=rel(A,P.T@gru@P))
    if max(errors.values())>1e-9 or (V>np.diag(np.linalg.inv(gru))*(1+1e-8)).any():
        raise ArithmeticError("Profile test failed")
    _,QP,P,_,_=prior_parts(np,n,q,ridge,smoothness)
    E=K@P
    U=project_rows(np,T,R,pp,n,q)
    Q=gru-(K.conj().T@K).real
    red=P.T@QP
    C,lams=factor_split(np,QP,red,(U.conj().T@U).real)
    proj=P@np.linalg.solve(red,QP.T)
    hf=Q+proj.T@(K.conj().T@K).real@proj
    exact=Q-Q@np.linalg.solve(hf,Q)
    errors.update(block_jv=rel(U,E),split=rel(C@C.T,exact))
    x=np.zeros((2,n,n,n))
    x[0]=np.cos(np.arange(n**3)).reshape((n,)*3)+1.2
    dx=np.zeros_like(x)
    dx[0]=np.sin(np.arange(n**3)).reshape((n,)*3)
    D,lam,v0=dct_prior(n,q,ridge,smoothness)
    P=material_basis(np,D)
    Kc=dct_rows(K,D)
    errors['dct_rows']=rel(Kc,K@P)
    B=(Kc.conj().T@Kc).real
    gates,_,_=variance_gates(np,P,lam,B,v0,.01)
    inv=np.linalg.inv(Q+P@B@P.T)
    inv0=np.linalg.inv(Q)
    lines=[eye]+[np.diff(z,axis=a).reshape(-1,n**3) for a in range(3)]
    for j,E in enumerate(lines):
        Var=((E@inv)*E).sum(axis=1)
        air=((E@inv0)*E).sum(axis=1)
        errors[f'prior_variance_{j}']=rel(v0[j].ravel(),air)
        errors[f'precision_gate_{j}']=rel(gates[j].ravel(),(1/Var-1/air)/.01)
    for klass in (Split,Flip,Edge,Root):
        from fresnel_dbim import LMOptions
        m=klass(pp.geometry,cal,None,xp=np,dtype=np.complex128,
                options=LMOptions(ridge=ridge,smoothness=smoothness,loss_max=0))
        m.columns=C
        m.gates=gates
        grad,normal=m._prior_linearization(x)
        slope=float(np.vdot(grad,dx))
        h=2.e-5
        numeric=(m._prior_cost(x+h*dx)-m._prior_cost(x-h*dx))/(2*h)
        errors[klass.policy+"_gradient"]=float(abs(numeric-slope)/max(np.linalg.norm(grad)*np.linalg.norm(dx),1e-15))
        assert float(np.vdot(normal(dx),dx))>0
    if max(errors.values())>1e-8:
        raise ArithmeticError("Split test failed")
    return {**details,**errors}


def tangent(cal,keys,observed,output,xp):
    """Born proxy on a fixed coarse orthogonal subspace, and raw receive Grams.

    No target labels or held waves. Neither object enters the optimizer.
    """
    n,q=24,6
    idx,c = pieces(xp,n,q)
    probe = xp.sin(xp.arange(q**3,dtype=xp.float64)*.4839)
    direction = (c*probe[idx]).reshape(n,n,n)
    state = {}
    A = xp.zeros((q**3,q**3),dtype=xp.float64)
    err,energy = 0.,0.
    for f in np.unique(keys[:,0]):
        f=int(f)
        hit = keys[:,0]==f
        inst = cal.by_frequency[f]
        pp = FresnelPorts(cal.geometry(n,.16),keys[hit],xp,np.complex128)
        tx,rx = pp.tx_incident,pp.rx_incident
        K=project_rows(xp,tx,rx,pp,n,q)
        du = pp.jv(tx,rx,direction)
        err = max(err,float(xp.linalg.norm(K@probe-du)/xp.linalg.norm(du)))
        alpha = inst.fit_weight**2*abs(inst.gain_pp)**2
        A += alpha*(K.conj().T@K).real
        energy += inst.fit_weight**2*np.vdot(observed[hit],observed[hit]).real
        H = pp.rx_scale*rx.reshape(len(rx),-1)
        if inst.conjugate_model:
            H = H.conj()
        state[f"angles_{f}"]=pp.rx_keys
        state[f"gram_{f}"]=xp.asnumpy(H@H.conj().T)
    if err>1e-10:
        raise ArithmeticError("Extended block basis disagrees with original jv")
    G = xp.asnumpy(A)/energy
    np.savez_compressed(output,**state,born_gram=G,jv_relative_error=err)
    return dict(relative_error=err,active_rows=len(keys))
