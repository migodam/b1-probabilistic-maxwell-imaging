"""Legal input: local spectra. No estimated target network, truth or withheld waves."""
import os
for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
from pathlib import Path
import numpy as np
from scipy.linalg import svd,svdvals
import csv,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'highres'))
import run_a as a
import current_a as ca
sys.path.insert(0,str(HERE/'cavity'))
import common as b

def fixtures():
    trial=a.Trial('four_cubes',70,'pf',48.)
    for i,f in enumerate(trial.models):
        s,_,_,_=f.evaluate(trial.x0)
        _,_,c,q=ca.power_basis(f)
        yield '16-port',f.freq,(s+s.T)/2,c,q,a.ACTIVE,trial.gamma[i]
    for geo in b.GEOS:
        study=b.study_for(geo)
        A,gamma,_,_,_=b.ctl.observation(study,b.ctl.Case(geo,b.COND,0))
        s0,bb,c,g,q=b.effective_waves(study.model,A)
        s=s0+c@b.solve_current(bb,g,np.full(216,.12))
        yield geo,3.,(s+s.T)/2,c,q,A,gamma

def stacked(W,cq):
    # The full auxiliary tangent uses symmetric extension, with row-major vectorization.
    i,j=np.triu_indices(4)
    wt=W.transpose(0,2,1)
    h=wt@cq
    return ((h[:,i,:,None]*wt[:,j,None,:]+h[:,j,:,None]*wt[:,i,None,:])*.5).reshape(len(W)*10,-1)

def main():
    rows=[]
    spectra={}
    for geo,f,s,c,q,active,gamma in fixtures():
        p=len(s)
        w=b.load_transfer(s,active,gamma)
        g=np.zeros_like(gamma[:1])
        fixed=b.load_transfer(s,active,g)
        for k,W in ((0,fixed),(1,w[:1]),(3,w[:3]),(len(w),w)):
            L=stacked(W,c@q)
            aa,bb=L[:,:4*p],L[:,4*p:]
            u,sa,va=svd(aa,full_matrices=False)
            _,sig,vh=svd(L,full_matrices=False)
            floor=sig[0]*1.e-10
            u=u[:,sa>floor]
            cond=bb-u@(u.conj().T@bb)
            sb=svdvals(cond)
            sid=f'{geo}_{f:.1f}_{k}'
            for label,val in zip(('all','A','B'),(sig,sa,sb)):
                spectra[sid+'_'+label]=val/sig[0]
            for thresh in (1.e-10,.001,.01,.03,.1):
                cut=sig[0]*thresh
                r,ra,rb=[int((v>=cut).sum()) for v in (sig,sa,sb)]
                if thresh==1.e-10:
                    assert r==ra+rb
                share=float(np.linalg.norm(vh[:r,4*p:])**2/r)
                rows.append(dict(geometry=geo,ghz=f,ports=p,codes=k,relative_threshold=thresh,
                     inputs=3*(12 if p==16 else 6)**3,complex_rows=len(L),joint=r,
                     active=ra,incremental_B=rb,weight_B=share,smax=sig[0],
                     smin_positive=sig[int((sig>floor).sum())-1]/sig[0],
                     conditional_B_top_relative=sb[0]/sig[0],
                     anchor=.025 if p==16 else .12))
                if thresh==.01:
                    print(sid,r,ra,rb,round(share,4),flush=True)
    dest=HERE/'evidence'
    dest.mkdir(exist_ok=True)
    with (dest/'geometry.csv').open('w',newline='') as out:
        db=csv.DictWriter(out,fieldnames=rows[0])
        db.writeheader()
        db.writerows(rows)
    np.savez_compressed(dest/'geometry.npz',**spectra)

if __name__=='__main__':
    main()
