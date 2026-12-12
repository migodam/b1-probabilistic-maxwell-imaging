"""Schur elimination of complex wave sources and one real grid-discrepancy variable per frequency."""
from grid import *
from search import Problem

class Waves(Problem):
    def __init__(self,nets,xobs,sigma,codes,blank):
        self.g=nets
        self.y=xobs
        self.sigma=sigma
        self.codes=codes
        self.s0=blank
        self.delta=np.array([np.linalg.norm(take_upper(coded(s,c)-y))**2 for s,c,y in zip(blank,codes,xobs)])
        self.saved={}
        self.fisher=False
        self.loaded=False
        self.cache={}
    def prepare(self,g,load):
        self.g=g
        self.loaded=load
        key=(g.n,load)
        if key not in self.cache:
            self.wave_gram(1.)
            self.cache[key]=self.U,self.V,self.GvV,self.Qscale
        self.U,self.V,self.GvV,self.Qscale=self.cache[key]
        self.gamma=1.
    def tangent_small(self,x,state,tx,tau,delta):
        nf=len(state.e)
        ds=self.g.ds(state)@tx.to(t.complex64)
        dr=tensor(np.array([coded(s,c,derivative=True)[1] for s,c in zip(state.S,self.codes)])/self.sigma,t.complex64)@ds
        R=self.physical(state)
        f=t.cat((R[:,:,None],dr),dim=-1)
        L=None
        if tau>0:
            L=self.whitener(x,state,tau)
            f=t.linalg.solve_triangular(L,f,upper=False)
        f=realpair(f)
        bias,atten=None,None
        if delta is not None:
            if L is not None:delta=t.linalg.solve_triangular(L,delta[:,:,None],upper=False).squeeze(-1)
            delta=realpair(delta)
            power=t.linalg.vector_norm(delta,dim=1,keepdim=True)
            bias=delta/power.clamp_min(1e-7)
            floor=tensor(np.sqrt(self.delta[:nf])*.08/self.sigma,t.float32)[:,None]
            atten=1.-t.rsqrt(1.+(power/floor).square().clamp_max(15.))
            f=f-bias[:,:,None]*((bias[:,None,:]@f)*atten[:,:,None])
        return f[:,:,0].flatten(),f[:,:,1:].reshape(-1,len(tx[0])),(L,bias,atten)
    def reduced_cost(self,residual,metric):
        L,bias,atten=metric
        if L is not None:
            residual=t.linalg.solve_triangular(L,residual[:,:,None],upper=False).squeeze(-1)
        f=realpair(residual)
        if bias is not None:f=f-bias*(bias*f).sum(1,keepdim=True)*atten
        return float(t.sum(f*f))
