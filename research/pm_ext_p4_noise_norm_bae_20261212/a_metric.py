"""Independent-sample regression and real, correlated two-grid Port–Maxwell errors."""
from a_prior import HERE,ROOT,WORK,M,FREQ
from contract import (ACTIVE,ACTIVE_UPPER,UPPER,coded,load_transfer,load_states,
                      corresponding_real_jac,take_upper,real_rows,write_npz,write_json)
from scipy import linalg as la
import numpy as np
from functools import lru_cache
import time

SOURCE=ROOT/'.artifacts/port_maxwell_highres_3d_benchmark_20261211'
PARENT=HERE.parent/SOURCE.name
def store(n):return SOURCE/('mps_16x32' if n==16 else '')
def setup(n):
    with np.load(store(n)/'legal/design.npz') as d:
        assert int(d['n'])==n and np.array_equal(d['frequency_ghz'],FREQ)
        return d['codes'],d['gamma'],d['background_s']
def prior(n):
    out=[]
    for j,f in enumerate(FREQ):
        with np.load(WORK/'prior'/f'grid{n}_band{j}.npz') as z:
            assert np.max(z['defect'])<=1.e-5 and z['frequency']==f and len(z['seed'])==M
            out.append((z['sc'],z['sf']))
    co,fi=np.stack(out,axis=2)
    return co,fi
def upper(v):return v[...,UPPER[0],UPPER[1]]
def pack(v):return np.concatenate((v.real,v.imag),axis=-1)
def scale(q):return np.linalg.norm(q,axis=-1,keepdims=True)/np.sqrt(2*q.shape[-1])
def fit(q,d):
    unit=scale(q)
    b=(((q.conj()*d).sum(-1)/(np.abs(q)**2).sum(-1)).mean(0))[:,None]
    z=(d-b*q)/unit
    c=z.mean(0)
    cols=pack(z-c).transpose(1,2,0)/np.sqrt(len(q)-1)
    var=(cols**2).sum((1,2))/cols.shape[1]
    return b,c,cols,var
def condition(model,test,rho):
    b,c,l,v=model
    a=scale(test)
    mu=pack(b*test+c*a)
    return mu, l*a[:,:,None]*np.sqrt(1-rho),rho*v*a[:,0]**2

def prior_cv(n):
    """Only prior members leave out, one complete multi-frequency volume per fold."""
    t=time.perf_counter()
    co,fi=prior(n)
    q=upper(co-setup(n)[-1]); d=upper(fi-co)
    choices=[.1,.3,.5,.7,.9,.98]
    loss=np.zeros((M,len(choices))); stats=[]
    for i in range(M):
        ids=np.arange(M)!=i
        model=fit(q[ids],d[ids])
        for j,rho in enumerate(choices):
            mu,u,v=condition(model,q[i],rho)
            r=(pack(d[i])-mu).ravel()
            L=u.reshape(len(r),-1)
            D=np.repeat(v,mu.shape[1])
            G=np.eye(L.shape[1])+(L.T/D)@L
            z=L.T@(r/D)
            maha=r@(r/D)-z@np.linalg.solve(G,z)
            loss[i,j]=.5*(maha+np.log(D).sum()+np.linalg.slogdet(G)[1]+len(r)*np.log(2*np.pi))/len(r)
        stats.append([i,np.linalg.norm(pack(d[i])),np.linalg.norm(mu),np.linalg.norm(r),
                      np.sqrt(np.sum(u**2)+np.sum(D)+np.sum(mu**2))])
    k=int(loss.mean(0).argmin())
    b,c,u,v=fit(q,d)
    folder=WORK/'moments'
    write_npz(folder/f'n{n}.npz',beta=b,intercept=c,columns=u,band_variance=v,
              direct_mean=pack(d).mean(0),direct_columns=pack(d-d.mean(0)).transpose(1,2,0)/np.sqrt(M-1),
              rho=choices[k],n=n,loo_loss=loss)
    write_json(folder/f'n{n}.json',dict(n=n,shrinkage_grid=choices,chosen=choices[k],
        nll_per_real=loss.mean(0).tolist(),nll_folds=loss.tolist(),loo_norms=stats,
        columns='prior_index,observed,mean,residual,predicted_rms_norm',
        beta_real=b.real.ravel().tolist(),beta_imag=b.imag.ravel().tolist(),
        cv_seconds=time.perf_counter()-t))
    print('prior CV',n,loss.mean(0),choices[k],flush=True)

@lru_cache(maxsize=2)
def moments(n):
    with np.load(WORK/'moments'/f'n{n}.npz') as p:
        return tuple(p[x] for x in ('beta','intercept','columns','band_variance')),float(p['rho'])

@lru_cache(maxsize=8)
def gamma_derivative(n,j):
    code=setup(n)[0]
    h=1e-5
    dev=np.eye(code.shape[1]*9).reshape(-1,code.shape[1],3,3)*h
    def g(x):return load_states(code,FREQ[j],x)
    return np.stack([(g(1+w)-g(1-w))/(2*h) for w in dev],axis=-1)
def rlc_tangent(s,gamma,dg):
    outgoing=(s@load_transfer(s,ACTIVE,gamma))[:,np.setdiff1d(np.arange(len(s)),ACTIVE)]
    r,t=ACTIVE_UPPER
    jac=(outgoing[:,:,r]*outgoing[:,:,t]).transpose(0,2,1)@dg
    return real_rows(jac.reshape(-1,dg.shape[-1]))

class Metric:
    """y is already divided by per-real thermal sigma. Whitening W'W = C^{-1}."""
    def __init__(self,n,view,sc,sigma):
        _,gamma,blank=setup(n)
        model,rho=moments(n)
        mean,u,v=condition(model,upper(sc-blank),rho)
        maps=[]; jit=[]
        for i,s in enumerate(sc):
            if view=='ideal':
                maps.append(np.eye(272));jit.append(np.zeros((272,0)))
            else:
                maps.append(corresponding_real_jac(coded(s,gamma[i],derivative=True)[1]))
                jit.append(rlc_tangent(s,gamma[i],gamma_derivative(n,i))*.005/np.sqrt(3))
        self.maps=np.stack(maps)
        self.mu=(self.maps@mean[...,None]).reshape(-1)/sigma
        self.U=(self.maps@u)/sigma
        self.G=np.stack(jit)/sigma
        self.shrink=np.sqrt(v)[:,None,None]*self.maps/sigma
        self.m=len(self.mu)//4
        self.diag_grid=(self.shrink**2).sum(-1)+(self.U**2).sum(-1)
        self.diag_switch=(self.G**2).sum(-1)
        self.sdev=float(np.sqrt(1+np.mean(self.diag_grid+self.diag_switch)))
        self.grid_pred=np.sqrt(np.mean(self.diag_grid+self.mu.reshape(4,-1)**2,axis=1))
        self.switch_pred=np.sqrt(self.diag_switch.mean(1))
        self.L=np.stack([np.linalg.cholesky(np.eye(self.m)+h@h.T) for h in self.shrink])
        V=np.concatenate((self.U,self.G),axis=-1).reshape(len(self.mu),-1)
        Z=self.solveL(V)
        val,vec=np.linalg.eigh(Z.T@Z)
        w=np.sqrt(1+np.maximum(val,0.))
        self.A=(Z@vec)/np.sqrt(w*(w+1))
        self.logdet=2*(np.log(np.diagonal(self.L,axis1=1,axis2=2)).sum()+np.log(w).sum())
        # Apply the triangular pieces once, for the inexpensive inner products.
        self.inv=np.stack([la.solve_triangular(b,np.eye(self.m),lower=True,check_finite=False) for b in self.L])
    def solveL(self,x):
        return np.concatenate([la.solve_triangular(l,y,lower=True,check_finite=False)
            for l,y in zip(self.L,np.split(x,4))])
    def whiten(self,x,trans=False):
        vec=np.asarray(x)
        flat=vec.reshape(4,self.m,-1)
        if trans:
            z=flat.reshape(len(self.mu),-1)
            z=z-self.A@(self.A.T@z)
            return (self.inv.transpose(0,2,1)@z.reshape(flat.shape)).reshape(vec.shape)
        z=(self.inv@flat).reshape(len(self.mu),-1)
        return (z-self.A@(self.A.T@z)).reshape(vec.shape)
    def check(self):
        rng=np.random.default_rng(101)
        y=rng.standard_normal(len(self.mu))
        z=self.whiten(self.whiten(y),True)
        V=np.concatenate((self.U,self.G),-1).reshape(len(y),-1)
        yz=z+V@(V.T@z)+np.concatenate([l@(l.T@b) for l,b in zip(self.shrink,np.split(z,4))])
        e=np.linalg.norm(y-yz)/np.linalg.norm(y)
        assert e<1e-7
        return e
if __name__=='__main__':
    for n in (16,12):prior_cv(n)
