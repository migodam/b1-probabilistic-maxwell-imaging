"""Offline, training-only checks, cost and assembly of the paired learning data."""
import pathlib,json,csv,sys,io,zipfile,time
import numpy as np
from pathlib import Path
Z=Path(__file__).resolve().parent
U=Z.parent
ROOT=U.parents[1]
J=ROOT/'.artifacts'/U.name
K=J/Z.name
E=Z/'evidence'
def training_only(path):
    n=200;rows=[]
    data=np.empty((n,3,24,24,24),np.float32)
    levels=np.empty((n,8,12,12,12),np.float32)
    gt=np.empty((n,1,24,24,24),np.float32)
    tick=time.perf_counter();u=time.process_time()
    for i in range(n):
        f=K/'fit'/f'fit{i:03d}'
        log=json.loads(f.with_suffix('.json').read_text())
        assert log['idx']==i
        c=log['coarse'];b=log['block'];p=log['pilot']
        assert len(b['steps'])==2
        pde=max(r['error'] for r in c['audits']+b['audits'])
        jac=max(c['checks']+b['checks']+[p['probe'],p['qr'],p['norm_error']])
        assert pde<=1.e-5 and jac<2.e-10
        assert p['after_q']<=p['before_q'] and p['relative_gap']>=-1.e-7
        assert c['front']['calibration_s']==0. and c['front']['simulate_s']==0.
        with np.load(f.with_suffix('.npz')) as a:
            assert set(a.files)=={'x','h','v','lev'}
            lev=a['lev'];rec=log['resolution']
            assert lev.shape==(8,12,12,12) and rec['probe']<1e-7 and rec['err']<1.e-7
            assert 0<=lev.min()<=lev.max()<1.+1.e-7 and np.isclose(lev.sum(),rec['trace'],rtol=1.e-7)
            levels[i]=lev
            groups=[float(z.mean()) for z in (lev[:1],lev[1:4],lev[4:7],lev[7:])]
            assert np.allclose(rec['by_degree'],groups,atol=1.e-13,rtol=1.e-13)
            data[i]=np.stack([a[k].reshape(24,24,24) for k in ('x','h','v')])
        with np.load(J/f'data/train/{i:04d}.npz') as q:
            assert float(q['sigma'])==log['sigma'] and int(q['seed'])==250612000+i
            gt[i,0]=q['x24']
            ps=dict(idx=i,source=f'train/{i:04d}',seed=int(q['seed']),family=str(q['family']),snr=int(q['snr']))
        assert data[i].min()>=0 and data[i].max()<=5.5
        e=np.linalg.norm((data[i]-gt[i]).reshape(3,-1),axis=1)/np.linalg.norm(gt[i])
        rows.append(dict(**ps,hardware=log['machine']['hardware'],elapsed_s=log['elapsed_s'],cpu_s=log['cpu_s'],
            coarse_s=c['total_s'],block_s=b['total_s'],prior_s=log['prior_s'],pilot_s=p['pilot_s'],check=jac,
            resolution_s=rec['resolution_s'],rank_eff=rec['trace'],probe=rec['probe'],err=rec['err'],
            ell0=groups[0],ell1=groups[1],ell2=groups[2],ell3=groups[3],
            pde=pde,fit_start=log['fit_start'],gap=p['relative_gap'],x_l2=float(e[0]),h_l2=float(e[1]),v_l2=float(e[2])))
        wait=(time.process_time()-u)/.22-(time.perf_counter()-tick)
        if wait>.05:time.sleep(wait)
    with (E/'trajectories.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    buf=io.BytesIO()
    np.savez(buf,inputs=data,levels=levels,truth=gt,index=np.arange(n))
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as pack:
        for file in ('execute.py','learn.py','innovation.py','resolution.py'):
            p=Z/file;pack.write(p,p.relative_to(ROOT))
        pack.writestr('pairs.npz',buf.getvalue())
    print('paired',n,'size',path.stat().st_size,flush=True)
