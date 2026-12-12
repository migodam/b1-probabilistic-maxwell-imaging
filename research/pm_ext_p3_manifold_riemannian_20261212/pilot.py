"""Use the first two legal bands only to predict the upper bands."""
from common import *
from stages import _sign_candidates
from time import perf_counter, process_time
import reconstruct as r
from scipy.optimize import least_squares

def pilot(t,k,stage):
    blank,gamma,waves,sigma=inputs(t,k)
    begin,cpu=perf_counter(),process_time()
    model=r.fixtures(12)
    before=r.ledger_sum(model)
    obj=r.MaterialObjective(model,V,gamma,waves,sigma,stage)
    x=np.full(12**3,.025)
    for count,cap in r.LOW_BANDS:
        obj.use_bands(count)
        x=least_squares(obj.fun,x,jac=obj.jac,bounds=c.MATERIAL_BOUNDS,method='trf',
            tr_solver='lsmr',tr_options={'maxiter':28,'atol':1e-5,'btol':1e-5},
            max_nfev=cap,**r.TOLERANCE).x
    pred=[]; err=obj.max_state
    for model_i in model[2:]:
        s,_,_,a=model_i.evaluate(x)
        if not np.isfinite(a) or a>1e-5:raise ArithmeticError(a)
        pred.append(s)
        err=max(err,a)
    return dict(x=x,pred=np.array(pred),state=err,seconds=perf_counter()-begin,
        cpu=process_time()-cpu,mvp=r.original_mvp(model,before),nfev=obj.count)

def compare(S,W,p):
    d,I,J,prod=_sign_candidates(16,tuple(c.ACTIVE))
    a=S[I,J].conj()*p[I,J]
    ab=np.isin(I,c.ACTIVE)^np.isin(J,c.ACTIVE)
    affinity=prod@a.real
    star=prod[:,ab]@a[ab].real
    ii,jj=c.UPPER
    vs=(d[:,ii]*d[:,jj])*p[ii,jj]-S[ii,jj]
    fisher=np.linalg.norm(np.c_[vs.real,vs.imag]@W.T,axis=1)**2
    return d,affinity,star,fisher
if __name__=='__main__':
    for t,k in CASES:
        stage=original(t,k)
        path=O/'pilot'/f'{t}_{k}.npz'
        if not path.exists(): c.write_npz(path,**pilot(t,k,stage))
        got=load(path)
        for j,p in enumerate(got['pred'],2):
            d,a,b,f=compare(stage['scattering'][j],stage['whiten'][j],p)
            print(t,k,j,got['seconds'],[(mask(d[np.argmax(v)]),np.sort(v)[-2:].tolist(),v[0]) for v in (a,b,-f)],flush=True)
