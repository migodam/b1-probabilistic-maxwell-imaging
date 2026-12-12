"""Anonymous A/B-only chart and innovation calibration. No C-arm data read."""
from settings import WORK, np, now, savez
from branch_history import F
from branch_model import Local, series_board, anchor_covariance
from calibration import Chart,fit_chart
from bench import get_ideal, STATES
from simulate import SIGMA,loads_at
from concurrent.futures import ProcessPoolExecutor
import os,sys,platform,scipy

def run_case(p):
    dest=WORK/'cache'/p.name
    if dest.is_file():return
    started=now()
    with np.load(p,allow_pickle=False) as z:
        meta=dict(z)
    raw=meta['prefix']
    n=raw.shape[-1]
    board=series_board(n,.5)
    known=loads_at(board,np.broadcast_to(np.eye(n),(len(F),n,n)))
    fixture=np.stack([board[k] for k in ['off','series','series_witness']],axis=1)
    ideal=get_ideal(known)
    recovered='a' not in meta
    valid=np.isfinite(meta['roots']).all(axis=(-2,-1))
    roots=np.where(valid[...,None,None],meta['roots'],0.)
    count,limit=valid.shape
    d=n*(n+1)
    means=np.zeros((count,limit,d))
    L=np.zeros((count,limit,d,d))
    W=np.zeros((count,limit,2*d,2*d))
    fail=np.zeros(count,bool)
    max_b=0.
    charts=[]
    for k in range(count):
        if recovered:
            chart,info=fit_chart(known[k],raw[:len(STATES),k],ideal[k])
            fail[k]=not(info['success'] and info['locally_identifiable'])
        else:
            chart=Chart(*[meta[m][k] for m in ('a','k','q')])
            fail[k]=meta['failed'][k]
        charts.append(chart)
        fit=Local(chart,fixture[k],np.stack([raw[-1,k],np.zeros((n,n),complex)]))
        anc=anchor_covariance(chart,known[k],SIGMA)
        for h in np.flatnonzero(valid[k]):
            u=roots[k,h]
            r,J=fit.rj(u)
            max_b=max(max_b,float(np.linalg.norm(r[:d])))
            T=np.hstack([-J[d:]@np.linalg.pinv(J[:d],rcond=1.e-11),np.eye(d)])
            C=fit.raw_covariance(u,known[k],SIGMA,chart_cov=anc)
            means[k,h]=T@r
            L[k,h]=np.linalg.inv(np.linalg.cholesky(T@C@T.T))
            W[k,h]=np.linalg.inv(np.linalg.cholesky(C))
    chart_data={m:np.stack([getattr(c,m) for c in charts]) for m in ('a','k','q')}
    duration=now()-started
    savez(dest,**chart_data,board=fixture,known=known,valid=valid,roots=roots,mean=means,factor=L,W=W,
          B=raw[-1],failed=fail,front_seconds=duration,recovered=recovered,max_b=max_b)
    print('calibration',int(recovered),n,round(max_b,11),sum(fail),duration.round(3).tolist(),flush=True)

def main():
    print('Python',platform.python_version(),'NumPy',np.__version__,'SciPy',scipy.__version__,
          'OS',platform.system(),platform.machine(),'CPU',os.cpu_count(),flush=True)
    jobs=sorted((WORK/'inputs'/'ab').glob('*.npz'))
    assert len(jobs)==48
    workers=int(os.environ.get('PM_V2_F_WORKERS','1'))
    if workers==1:
        for job in jobs:run_case(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(run_case,jobs))
    assert len(list((WORK/'cache').glob('*.npz')))==48
    print('done',flush=True)

if __name__=='__main__':
    main()
