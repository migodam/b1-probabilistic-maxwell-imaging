"""Paired CPU campaign. Fit data only, no holdout code imported."""
from physics import *
import argparse
from masked import reference
from cie3d import _Frequency,CIEBlock,PAPER_STAGES,_material_least_squares

class Session:
    def __init__(self,target,arm):
        self.t0=time.perf_counter(); self.c0=time.process_time()
        self.target=target; self.arm=arm; self.folder=OUT/target/arm
        self.folder.mkdir(parents=True,exist_ok=True)
        self.setup=json.loads((OUT/target/'input/shared.json').read_text())
        self.idx,self.fs=read(target)
        self.x=np.zeros(K); self.cost=1.
        self.hist=[]; self.proposals=[]; self.states=[]; self.best_step=0
        _,_,self.pred=audit(self.fs,self.x)
        self.entry('air',step=0,fit=1.,residual=0.,accepted=True)
    def elapsed(self): return time.perf_counter()-self.t0+self.setup['setup_wall']
    def entry(self,kind,**kw):
        self.hist.append(dict(kind=kind,wall=self.elapsed(),cpu=time.process_time()-self.c0+self.setup['setup_cpu'],**kw))
    def attempt(self,x,step,**more):
        cost,rmax,p=audit(self.fs,x)
        wall=self.elapsed(); take=cost<self.cost and wall<=CAP
        self.proposals.append(x.copy())
        self.entry('audit',step=step,fit=cost,residual=rmax,accepted=take,late=wall>CAP,
                   array=len(self.proposals)-1,**more)
        if take:
            self.cost,self.pred,self.x=cost,p,x.copy()
            self.best_step=step
        print(self.target,self.arm,step,round(wall,3),cost,take,flush=True)
        return take
    def seal(self,stop):
        chi=np.zeros(N**3); chi[self.idx]=self.x
        np.savez_compressed(self.folder/'sealed.npz',idx=self.idx,chi=chi.reshape((N,)*3),proposals=self.proposals,
                            fit_wave=np.concatenate([bpred[b.rx,b.src] for bpred,b in zip(self.pred,self.fs)]))
        dump(self.folder/'receipt.json',dict(target=self.target,arm=self.arm,cap=CAP,
             setup=self.setup,stop=stop,fit=self.cost,best_step=self.best_step,wall=self.elapsed(),
             cpu=time.process_time()-self.c0+self.setup['setup_cpu'],history=self.hist,states=self.states))
        print(self.target,self.arm,stop,self.elapsed(),self.cost,flush=True)

class Restricted:
    """Exact thin row factor of the 3D inverse FFT restricted to active voxels.

    Use F = L Q, Q Q* = I. PR vectors initialized at zero stay in range Q*.
    The coefficient norm, gradient inner products and search directions agree.
    """
    def __init__(self,idx,mf):
        self.idx=idx; self.mf=mf; self.indices=np.arange(K)
        coords=np.array(np.unravel_index(idx,(N,)*3)).T
        nu=np.arange(-mf,mf)
        gram=np.ones((K,K),complex)
        for x in coords.T:
            a=np.exp(2j*np.pi*x[:,None]*nu/N)/np.sqrt(N)
            gram*=a@a.conj().T
        w,v=np.linalg.eigh(gram)
        self.L=v*np.sqrt(np.maximum(w,0))
        self.H=self.L.conj().T
    def decode(self,c): return (self.L@c.reshape(K,-1)).reshape(3*K,-1)
    def adjoint(self,x): return (self.H@x.reshape(K,-1)).reshape(K,3,-1)
    def transfer(self,prev,c):
        # Nested Fourier bands. New minimum-norm equivalent current field.
        return np.linalg.lstsq(self.L,prev.decode(c).reshape(K,-1),rcond=1e-12)[0].reshape(c.shape)

def cie_control(s):
    ff=[]
    for b in s.fs:
        block=CIEBlock(b.e,b.data,b.h,lambda j,b=b:b.g@j,
                       lambda j,b=b:b.g.conj().T@j,b.mask,b.f)
        if s.arm=='PS-CIE-I':
            block,eprime,d=reference(b)
        ff.append(_Frequency(block,np,np.dtype('complex128'),.10,False))
        if s.arm=='PS-CIE-I':
            ff[-1].inc=eprime
            s.entry('masked_reference',f=b.f,d=float(d),step=0)
    chi=np.zeros(K,complex)
    step=0; four=None
    for stage_id,st in enumerate(PAPER_STAGES,1):
        prev,four=four,Restricted(s.idx,st.mf)
        for f in ff:
            c=f.coeff
            f.coeff=None
            f.expand(four,None)
            if c is not None: f.coeff=four.transfer(prev,c)
        for i in range(1,st.max_steps+1):
            if s.elapsed()>=CAP:return 'wall_limit'
            step+=1
            parts=[f.step(chi,four,st,False) for f in ff]
            num,den,const,change,power,de=[sum(row) for row in zip(*parts)]
            beta=st.beta_material
            targ=np.divide(num,den,out=beta*chi/(1+beta*chi),where=den>0)
            chi=_material_least_squares(targ,chi,beta,((0,7),(0,0)),np)
            rms=float(np.sqrt(change/sum(f.inc.shape[1] for f in ff)))
            xi=beta*chi/(1+beta*chi)
            state=float(const+np.sum(abs(xi)**2*den-2*(xi.conj()*num).real))
            gate=power>0 and rms<1e-3
            s.entry('auxiliary',stage=stage_id,stage_step=i,step=step,coefficient_rms=rms if np.isfinite(rms) else None,
                    state_objective=state,data_objective=float(de),gate=bool(gate))
            if s.elapsed()>=CAP:return 'wall_limit'
            if i in (1,2) or i%4==0 or gate or i==st.max_steps:
                s.attempt(chi.real,step,stage=stage_id)
            if gate:break
    return 'coefficient_gate' if gate else 'stage_cap'

def fit(target,arm):
    s=Session(target,arm)
    stop=cie_control(s) if arm in ('CIE-I','PS-CIE-I') else lm(s)
    s.seal(stop)

def tangent_fields(b,x,arm,step,states):
    # Tangents use one common material at all frequencies.
    E=np.c_[b.e,(b.h/b.scale).T]
    if not x.any():return E
    if arm=='DBIM':
        J,r=exact(b.g,x,E)
        states.append(dict(outer=step,f=b.f,inner=1,original=r,loaded=r))
        return E+b.g@J
    F=np.c_[E,b.B]
    xc=x.repeat(3)[:,None]
    ref_load=norm(xc*F); ref_orig=norm(xc*E)
    J=np.zeros_like(F); psi=np.zeros_like(F); u_psi=np.zeros_like(F)
    R=xc/(1+BETA*xc); S=(1+1j*GAMMA*xc)/(1-1j*GAMMA*xc)
    W=F
    for k in range(1,STEPS+1):
        if arm in ('CIE','PS-CIE'):
            J=R*(W+BETA*J)
            W=F+b.gv@J
        else:
            psi=.5*(psi+(S-1)*F+S*u_psi)
            u_psi=b.U@psi
            J=(psi-u_psi)/(2j*GAMMA)
            W=F+.5*(psi+u_psi)
        Y=J[:,:E.shape[1]]; T=W[:,:E.shape[1]]
        condition=1.
        if b.B.shape[1]:
            V=J[:,E.shape[1]:]
            A=np.eye(b.B.shape[1])-1j*b.B.T@V
            condition=float(np.linalg.cond(A))
            add=np.linalg.solve(A,1j*b.B.T@Y)
            Y=Y+V@add
            T=T+W[:,E.shape[1]:]@add
        raw=norm(Y-xc*T)/ref_orig
        loaded=norm(J-xc*W)/ref_load
        states.append(dict(outer=step,f=b.f,inner=k,original=float(raw),loaded=float(loaded),schur_condition=condition))
    # Restored total field must implement the unmodified incident wave and Green operator.
    defect=norm(T-(E+b.g@Y))/max(norm(T),1e-30)
    states[-1]['restoration_error']=float(defect)
    assert defect<1e-8
    return T

def normal(s,step):
    A=np.zeros((K,K)); h=np.zeros(K)
    for b,p in zip(s.fs,s.pred):
        T=tangent_fields(b,s.x,s.arm,step,s.states)
        ns=b.e.shape[1]
        tx=np.ascontiguousarray(T[:,:ns].T.reshape(ns,K,3))
        rx=np.ascontiguousarray(T[:,ns:].T.reshape(-1,K,3))
        i,j=np.where(b.mask)
        jac=b.scale*np.einsum('ijk,ijk->ij',rx[i],tx[j])
        d=(b.data-p)[b.mask]
        w=float(b.weight)
        A+=w*(jac.conj().T@jac).real
        h+=w*(jac.conj().T@d).real
    return A,h

def lm(s):
    if s.arm!='DBIM':
        for b in s.fs:
            shape(b,s.arm in ('PS-CIE','Port-DR'))
            if s.arm in ('DR','Port-DR'):cayley(b)
    s.entry('setup',step=0)
    damping=.07
    for step in range(1,11):
        if s.elapsed()>=CAP:return 'wall_limit'
        old=s.cost
        A,h=normal(s,step)
        s.entry('tangent',step=step)
        for trial in range(1,5):
            if s.elapsed()>=CAP:return 'wall_limit'
            delta=np.linalg.solve(A+damping*np.diag(np.maximum(A.diagonal(),1e-15)),h)
            candidate=np.clip(s.x+delta,0,7)
            accept=s.attempt(candidate,step,damping=damping,trial=trial)
            if s.elapsed()>=CAP:return 'wall_limit'
            if accept:
                if (old**2-s.cost**2)/old**2<1e-4:return 'relative_progress'
                damping=max(.5*damping,1e-5)
                break
            damping*=5
        else:return 'rejected_round'
    return 'outer_cap'
