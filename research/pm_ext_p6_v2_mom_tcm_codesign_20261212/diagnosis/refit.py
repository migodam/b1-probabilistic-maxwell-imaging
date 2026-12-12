"""Paired noise, grid, and prior ablations. Only training waves enter the optimizer."""
from core import *
from unittest.mock import patch
from scipy.optimize import least_squares

def arm_conditions():
    return list(product((5,6),('noise','clean'),('both','none')))+[(6,'noise','ridge'),(6,'noise','gradient')]

def fit(m,d,y,reg):
    basis=old.prior(5)
    # Only the penalty rows change. Retain the P6 solver's bound, initializer, derivative,
    # convergence test, re-evaluated fitted waves, and explicit original cost check.
    s={'both':basis,'none':basis[:0],'ridge':basis[:125],'gradient':basis[125:]}[reg]
    with patch.object(old,'prior',lambda n:s):
        return old.fit_one(m,d,y,limit=120)

def run():
    start=now()
    jobs=arm_conditions()
    result=[]
    waves={name:read(OUT/f'{name}_train.npz') for name in NAMES}
    models={name:fixture(name) for name in NAMES}
    for j,obj in enumerate(CASES):
        for n,noise,reg in jobs[j:]+jobs[:j]:
            for name in NAMES[j%3:]+NAMES[:j%3]:
                label=f'{name}_{j+1:02}_n{n}_{noise}_{reg}'
                t=now()
                y=waves[name][f'g{n}_{noise}'][j]
                opt,w,h,peak=fit(models[name],D[name],y,reg)
                row=dict(arm=name,object=obj,n=n,noise=noise,penalty=reg,key=label,
                         observation_id=f'{obj}/p6v2/diagnosis/{name}/n{n}_k20_3GHz/{noise}',
                         status=opt.status,message=opt.message,nfev=opt.nfev,njev=opt.njev,
                         cost=opt.cost,solver_optimality=opt.optimality,obs_res=rms(w-y)/CSIG,peak_S=peak,**cost(t))
                result.append(row)
                np.savez(SCR/(label+'.npz'),x=opt.x,active=w,hidden=h)
            tab('refit_log.csv',result)
            print(len(result),'/',6*len(jobs)*len(NAMES),label,cost(start),flush=True)
    fields={}
    for r in result:
        for k,v in read(SCR/(r['key']+'.npz')).items():
            fields[r['key']+'_'+k]=v
    np.savez_compressed(OUT/'refit_predictions.npz',**fields)
    receipt('refit',start,passed=len(result),capped=sum(r['status']==0 for r in result),
            median_nfev=float(np.median([r['nfev'] for r in result])))
if __name__=='__main__':run()
