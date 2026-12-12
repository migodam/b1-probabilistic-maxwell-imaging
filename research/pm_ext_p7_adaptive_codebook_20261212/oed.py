"""Online policy. No object name, hidden fields, fabrication errors or future waves."""
from time import perf_counter,process_time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import os
executor=None
from scipy.fft import idctn
from scipy.optimize import minimize
from settings import FIT_FREQS,UPPER,POOL,coded,load_states,ACTIVE_UPPER
from reconstruct import regularizer, fixtures, ledger_sum, original_mvp
from contract import real_rows,take_upper
from functools import lru_cache

@lru_cache(None)
def basis():
    u=np.zeros((64,12,12,12))
    u[(np.arange(64),*np.unravel_index(np.arange(64),(4,4,4)))]=1
    return np.ascontiguousarray(idctn(u,axes=(1,2,3),norm='ortho').reshape(64,-1).T)
@lru_cache(None)
def precision():
    d=regularizer(12)
    return (d.T@d).tocsr()
@lru_cache(None)
def prior():
    return basis().T@(precision()@basis())
@lru_cache(None)
def nominal():
    return np.array([load_states(POOL,f) for f in FIT_FREQS])

def tangent(x,cache=None):
    """Four open-circuit solves for a new x. All switches share these fields."""
    models=fixtures(12)
    ledger=ledger_sum(models)
    global executor
    if executor is None and int(os.getenv('P7_BAND_THREADS','1'))>1:
        executor=ThreadPoolExecutor(max_workers=int(os.getenv('P7_BAND_THREADS')))
    def evaluate(i):
        s,ds,c,res=models[i].evaluate(x,jac=True,cache=None if cache is None else cache[i][2])
        if not np.isfinite(res) or res>1e-5:
            raise ArithmeticError(res)
        return s,ds[UPPER],c,res
    state=list((executor.map if executor else map)(evaluate,range(4)))
    return state,original_mvp(models,ledger)

@lru_cache(None)
def empty_state():
    return tangent(np.zeros(1728))[0]

def partials(state,loads):
    """Rows per candidate: unique reciprocal channels, real and imaginary."""
    parts=[]
    for (s,ds,_,_),gamma in zip(state,loads):
        j=coded(s,gamma,derivative=True)[1]@(ds@basis())
        q=j.reshape(len(gamma),10,64)
        parts.extend([q.real,q.imag])
    return np.ascontiguousarray(np.concatenate(parts,axis=1))

def gram(state):
    j=partials(state,nominal())
    return j.transpose(0,2,1)@j

def weights(x,criterion):
    if criterion=='A':
        return np.eye(64)
    if criterion=='roi':
        g=np.linalg.norm(np.gradient(x.reshape(12,12,12)),axis=0).ravel()
        w=np.ones_like(x)
        w[np.argsort(-g,kind='stable')[:432]]=4
        return basis().T@(w[:,None]*basis())
    return None

def ld(a):
    return 2*np.log(np.diagonal(np.linalg.cholesky(a),axis1=-1,axis2=-2)).sum(-1)

def greedy(g,sigma,seen,count,weight=None):
    """Conditional greedy. Each new candidate is re-ranked after every pick."""
    p=prior()*sigma**2+g[seen].sum(axis=0)
    before=np.linalg.inv(p)*sigma**2
    used=np.zeros(len(g),bool)
    used[seen]=True
    picked,values=[],[]
    for _ in range(count):
        left=np.flatnonzero(~used)
        if weight is None:
            gain=ld(g[left]+p)-ld(p)
        else:
            gain=(np.einsum('ij,ji',weight,np.linalg.inv(p))-
                  np.einsum('ij,bji->b',weight,np.linalg.inv(g[left]+p)))*sigma**2
        best=int(np.argmax(gain))
        j=int(left[best])
        used[j]=True
        picked.append(j)
        values.append(float(gain[best]))
        p+=g[j]
    return picked,before,np.linalg.inv(p)*sigma**2,values

def update(state,x,obs,y,sigma,nb):
    """One approximate box-constrained Gauss-Newton step in 1728 voxels."""
    js,rs=[],[]
    for (s,ds,_,_),g,measured in zip(state[:nb],nominal()[:nb],y[:nb]):
        pred,dc=coded(s,g[obs],derivative=True)
        js.append(real_rows(dc@ds))
        rs.append(real_rows(take_upper(pred-measured)))
    j=np.ascontiguousarray(np.vstack(js)/sigma)
    r=np.concatenate(rs)/sigma
    # Minimize quadratic in next material; 36 L-BFGS-B iterations at most.
    r-=j@x
    p=precision()
    def fun(v):
        u=j@v+r
        pv=p@v
        return .5*(u@u+v@pv),j.T@u+pv
    res=minimize(fun,x,method='L-BFGS-B',jac=True,bounds=[(0.,5.5)]*len(x),
                 options={'maxiter':36,'ftol':1.e-7,'maxcor':8})
    if not np.all(np.isfinite(res.x)):
        raise ArithmeticError('bad temporary estimate')
    return .25*x+.75*res.x,res.nit,res.status

class Controller:
    def __init__(self,exploration,sigma,criterion='D'):
        self.obs=list(exploration)
        self.sigma=sigma
        self.criterion=criterion
        self.x=np.zeros(1728)
        self.state=empty_state()
    def decide(self,observed):
        started,cpu=perf_counter(),process_time()
        assert observed.shape==(4,len(self.obs),4,4)
        bands=(1,2,4,4)[(len(self.obs)-8)//4]
        t=perf_counter()
        x,nit,status=update(self.state,self.x,self.obs,observed,self.sigma,bands)
        u=perf_counter()
        state,mvp=tangent(x,self.state)
        self.x,self.state=x,state
        v=perf_counter()
        g=gram(state)
        a=perf_counter()
        ids,before,after,values=greedy(g,self.sigma,self.obs,4,weights(x,self.criterion))
        self.obs.extend(ids)
        codes=POOL[ids].copy()
        end=perf_counter()
        stats=dict(x_history=x.reshape(12,12,12),post_before=before,post_after=after,
                   gains=values,bands=bands,update_iterations=nit,update_status=status,
                   update_s=u-t,field_s=v-u,tangent_s=a-v,greedy_s=end-a,round_s=end-started,
                   round_cpu_s=process_time()-cpu,mvp=mvp,residual=max(b[3] for b in state))
        return codes,stats
