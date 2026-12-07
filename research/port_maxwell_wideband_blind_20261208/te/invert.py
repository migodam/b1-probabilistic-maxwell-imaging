"""Online reconstruction with common projected Gauss–Newton and smoothed TV.

This entry point uses only legal training waves, independently measured empty
matrices, and the common rig. It never loads named geometries or holdout files.
"""
import argparse
import json
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator,cg

from rig import FREQUENCIES, SIGMA, split_wave
from vie import Electric

HERE=Path(__file__).resolve().parent
BUDGETS=(30,90,180)
ARMS=('te','te_drop','tm')
SIZE=33
S=SIZE**2
TV_WEIGHT=.035
TV_EPS=.075
DAMP=.008


def tv_matrices():
    idx=np.arange(S).reshape(SIZE,SIZE)
    lo=np.r_[idx[:,:-1].ravel(),idx[:-1,:].ravel()]
    hi=np.r_[idx[:,1:].ravel(),idx[1:,:].ravel()]
    m=len(lo)
    return coo_matrix((np.r_[np.ones(m),-np.ones(m)],(np.tile(np.arange(m),2),np.r_[hi,lo])),shape=(m,S)).tocsr()


class Fit:
    def __init__(self,path,arm,n):
        self.kind=arm.split('_')[0]
        self.electric=[Electric(n,f,self.kind,drop=arm=='te_drop') for f in FREQUENCIES[:-1]]
        self.zb=np.load(path/f'{self.kind}_reference.npz')['empty'][:-1]
        self.tv=tv_matrices()
        self.ntv=self.tv.shape[0]
        self.eval_count=0
        self.eval_seconds=0.
        self.n=n

    def set_target(self,path,case):
        with np.load(path/f'{case}_{self.kind}.npz') as item:
            expected={f'f{f:.2f}_train_{group}' for f in FREQUENCIES[:-1] for group in ('same','cross')}
            if set(item.files)!=expected:
                raise ValueError(f'{case} legal observation has unexpected fields')
            order=np.triu_indices(12)
            same=(order[0]-order[1])%2==0
            target=np.empty((len(self.electric),len(same)),complex)
            for i,f in enumerate(FREQUENCIES[:-1]):
                target[i,same]=item[f'f{f:.2f}_train_same']
                target[i,~same]=item[f'f{f:.2f}_train_cross']
        self.target=target.ravel()
        self.scale=SIGMA*np.sqrt(self.target.size)

    def evaluate(self,m,jac=False,rtol=2e-9):
        start=perf_counter()
        self.eval_count+=1
        diff=self.tv@m
        tv_scale=np.sqrt(diff**2+TV_EPS**2)
        reg=TV_WEIGHT*np.mean(tv_scale-TV_EPS)
        wave,jacs,residual,iterations=[],[],[],[]
        for e,z in zip(self.electric,self.zb,strict=True):
            chi=np.asarray(e.modes@m).reshape(e.width,e.width)
            pred,tan,res,it=e.predict(chi,z,'train',jac=jac,rtol=rtol)
            if jac:
                wave.append(pred)
                jacs.append(tan)
            else:
                wave.append(pred[np.triu_indices(len(pred))])
            residual.append(res)
            iterations.append(it)
        r=(np.concatenate(wave)-self.target)/self.scale
        real_r=np.r_[r.real,r.imag]
        if jac:
            tan=np.vstack(jacs)/self.scale
            out=(real_r, np.r_[tan.real,tan.imag],diff,tv_scale)
        else:
            out=None
        self.eval_seconds+=perf_counter()-start
        return .5*float(real_r@real_r)+reg, out, float(np.linalg.norm(real_r)), residual, iterations


def gauss_newton(f,x,evaluated,damp):
    r,jac,diff,tv_scale=evaluated
    weights=TV_WEIGHT/(f.ntv*tv_scale)
    g=jac.T@r+f.tv.T@(weights*diff)
    blocked=((x<=1e-12)&(g>0))|((x>=7-1e-12)&(g<0))
    free=~blocked
    diag=np.sum(jac**2,axis=0)+np.asarray(f.tv.power(2).T@weights).ravel()+damp

    def matrix(a):
        v=a*free
        return free*(jac.T@(jac@v)+f.tv.T@(weights*(f.tv@v)))+damp*v+blocked*a

    t=LinearOperator((S,S),matvec=matrix)
    m=LinearOperator((S,S),matvec=lambda a:a/np.where(free,diag,1.))
    p,info=cg(t,-free.astype(float)*g,rtol=.08,atol=0,maxiter=42,M=m)
    return p,g,info


def verify_jacobian(fit):
    rng=np.random.default_rng(7152)
    direction=rng.normal(size=S)
    direction/=np.linalg.norm(direction)
    x=np.full(S,.42)
    _,j,_,_,_=fit.evaluate(x,True,rtol=1e-11)
    r,jac,*_=j
    step=.01
    _,plus,_,_,_=fit.evaluate(x+step*direction,True,rtol=1e-11)
    _,minus,_,_,_=fit.evaluate(x-step*direction,True,rtol=1e-11)
    return float(np.linalg.norm((plus[0]-minus[0])/(2*step)-jac@direction) /
                 np.linalg.norm(jac@direction))


def run(legal,out,arm,case,n,budgets):
    out.mkdir(exist_ok=True,parents=True)
    destination=out/f'{case}_{arm}.npz'
    if destination.exists() and destination.with_suffix('.json').exists():
        return
    start,cpu=perf_counter(),process_time()
    fit=Fit(legal,arm,n)
    fit.set_target(legal,case)
    overhead=perf_counter()-start
    x=np.zeros(S)
    # Checkpoint data always precede their stated wall-time cutoff.
    snapshots=[]
    history=[]
    initial=fit.evaluate(x,True,rtol=1e-11)
    obj,data,r,algebra,its=initial
    t=perf_counter()-start
    jac_witness=None
    damp=DAMP
    i=0
    stop='wall budget'
    max_algebra=max(algebra)
    while perf_counter()-start < budgets[-1]:
        p,g,cg_info=gauss_newton(fit,x,data,damp)
        if np.linalg.norm(x-np.clip(x-g,0,7))<2e-5:
            stop='projected gradient below tolerance'
            break
        if not np.isfinite(p).all() or p@g>=0:
            p=-g / max(1.,np.max(abs(g)))
        accepted=False
        trials=[]
        previous_x,previous_obj,previous_r,previous_t=x.copy(),obj,r,t
        for step in (1.,.5,.25,.125,.0625):
            if perf_counter()-start>=budgets[-1]:
                break
            candidate=np.clip(x+step*p,0,7)
            try:
                trial,_,curr_r,err,iterations=fit.evaluate(candidate)
            except RuntimeError as exc:
                trials.append({'step':step,'failure':str(exc)})
                continue
            max_algebra=max(max_algebra,max(err))
            trials.append({'step':step,'objective':trial,'train_rms_sigma':curr_r,'iterations':iterations})
            if trial<obj+1e-4*min(float(g@(candidate-x)),0.):
                candidate_result=fit.evaluate(candidate,True)
                obj,data,r,algebra,its=candidate_result
                x,t=candidate,perf_counter()-start
                accepted=True
                damp=max(damp*.7,1e-5)
                break
        since=perf_counter()-start
        for budget in budgets[len(snapshots):]:
            if since<budget:
                break
            snapshots.append((previous_x,previous_obj,previous_r,previous_t,i))
        history.append({'iteration':i+1,'clock_s':since,'accepted':accepted,'objective':obj,'train_rms_sigma':r,
                        'trust_damping':damp,'cg_state':cg_info,'line_search':trials})
        i+=1
        if not accepted:
            damp*=5.
            if damp>1e4:
                stop='damped line search stalled'
                break
        if i>=180:
            stop='180 Gauss–Newton updates'
            break
    while len(snapshots)<len(budgets):
        snapshots.append((x.copy(),obj,r,t,i))
    total_wall=perf_counter()-start
    temporary=destination.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,coefficients=np.array([el[0] for el in snapshots]).reshape(-1,33,33),
                        budgets_s=budgets,objectives=[el[1] for el in snapshots],
                        train_sigma=[el[2] for el in snapshots],actual_snapshot_s=[el[3] for el in snapshots],
                        completed_updates=[el[4] for el in snapshots])
    meta={'case':case,'arm':arm,'inverse_n':n,'budgets_s':budgets,'total_wall_s':total_wall,
          'process_cpu_s':process_time()-cpu,'setup_wall_s':overhead,'algebraic_residual_max':max_algebra,
          'wave_evaluation_wall_s':fit.eval_seconds,'wave_evaluations':fit.eval_count,
          'stop':stop,'peak_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'history':history}
    destination.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    temporary.replace(destination)
    print(case,arm,'train sigma',[round(el[2],3) for el in snapshots],round(total_wall,2),stop,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legal',type=Path,default=HERE/'legal')
    p.add_argument('--seal',type=Path,default=HERE/'sealed')
    p.add_argument('--arm',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--case',nargs='+',required=True)
    p.add_argument('--grid',type=int,default=80)
    p.add_argument('--budgets',type=float,nargs='+',default=BUDGETS)
    p.add_argument('--check-jacobian',action='store_true')
    a=p.parse_args()
    for case in a.case:
        for arm in a.arm:
            if a.check_jacobian:
                f=Fit(a.legal,arm,a.grid)
                f.set_target(a.legal,case)
                relative=verify_jacobian(f)
                print(case,arm,relative)
                if relative>1e-4:
                    raise RuntimeError('Wave Jacobian rejected by finite difference')
            else:
                run(a.legal,a.seal,arm,case,a.grid,tuple(a.budgets))
