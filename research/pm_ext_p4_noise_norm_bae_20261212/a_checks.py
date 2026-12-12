"""Verification on independent prior members, no test data or labels."""
import json
import numpy as np
from scipy import linalg as la
from a_metric import (WORK,setup,prior,FREQ,M,Metric,real_rows,take_upper,coded,load_states,rlc_tangent,gamma_derivative)
from a_score import write,OUT
from a_fit import checked,Objective,regularizer,ARMS
from contract import acquisition_times

def run():
    results=[];prior_costs=[];folds=[]
    for n in (16,12):
        code,g,b=setup(n);co,fi=prior(n)
        p=json.loads((WORK/'moments'/f'n{n}.json').read_text())
        for i,(loss,v) in enumerate(zip(p['nll_folds'],p['loo_norms'])):
            folds.append(dict(n=n,held_prior_id=i,selected=p['chosen'],
                         **{f'nll_{j}':s for j,s in zip(p['shrinkage_grid'],loss)},
                         observed_norm=v[1],mean_norm=v[2],error_norm=v[3],predicted_rms_norm=v[4]))
        for k,f in enumerate(FREQ):
            with np.load(WORK/'prior'/f'grid{n}_band{k}.npz') as z:
                prior_costs.append(dict(n=n,frequency=f,device=z['device'].item(),samples=M,
                    wall_s=z['total'].item(),cpu_s=z['cpu'].item(),rhs=int(z['rhs'].sum()),
                    worst_coarse=float(z['defect'][:,0].max()),worst_fine=float(z['defect'][:,1].max()),
                    cpu_fallback=int(z['fallback'].sum())))
        for v in ('ideal','coded'):
            sc=co[0];sig=acquisition_times(70)[v]['thermal_sigma']
            Q=Metric(n,v,sc,sig)
            # Form a dense covariance independently of the implemented block whitening.
            Z=np.concatenate((Q.G,Q.U),-1).reshape(len(Q.mu),-1)
            C=np.eye(len(Q.mu))+Z@Z.T+la.block_diag(*(d@d.T for d in Q.shrink))
            rng=np.random.default_rng(149)
            e=rng.normal(size=(len(C),3))
            ref=la.solve(C,e,assume_a='pos')
            ours=Q.whiten(Q.whiten(e),True)
            wd=np.linalg.norm(ours-ref)/np.linalg.norm(ref)
            lhs=Q.whiten(e);test=rng.normal(size=e.shape)
            ad=abs(np.vdot(lhs,test)-np.vdot(e,Q.whiten(test,True)))/max(abs(np.vdot(lhs,test)),1.)
            ld=abs(Q.logdet-2*np.log(np.diag(la.cholesky(C))).sum())
            r0=rng.normal(size=(12,3,3))
            fd=0.
            if v=='coded':
                for i,f in enumerate(FREQ):
                    def wave(h):return real_rows(take_upper(coded(sc[i],load_states(code,f,1+h*r0))))
                    h=1e-4
                    num=(wave(h)-wave(-h))/(2*h)
                    jac=rlc_tangent(sc[i],g[i],gamma_derivative(n,i))@r0.ravel()
                    fd=max(fd,np.linalg.norm(num-jac)/np.linalg.norm(num))
            y=sc if v=='ideal' else np.stack([coded(s,g[k]) for k,s in enumerate(sc)])
            x=rng.random(64);R=regularizer(4)
            base=[(z,rng.normal(size=(272,64))*1e-5,None,1e-7) for z in sc]
            jacerrors=[checked(Objective(arm,None,base,Q,v,g,y,sig,R).jac(x)) for arm in ARMS]
            assert wd<1.e-8 and ad<1.e-8 and fd<1.e-5 and ld<1.e-6
            results.append(dict(n=n,view=v,relative_inverse=wd,relative_adjoint=ad,logdet_abs=ld,
                                RLC_fd=fd if v=='coded' else None,test_jac_adjoint=max(jacerrors)))
    write('a_prior_costs.csv',prior_costs);write('a_checks.csv',results);write('a_prior_loo.csv',folds)
    print(*results,sep='\n')
if __name__=='__main__':run()
