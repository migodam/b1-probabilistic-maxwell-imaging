"""Hold-out noise replay with the original five-start fit. No geometry refits."""
import sys,os,time,resource,json,itertools,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent;R=P.parents[1];D=P/'data';W=Path(os.environ.get('ABC_WORK',R/'.artifacts'/P.name))/'c2'
C=R/'research/paper_c_interventions_20261215/em3d'
sys.path.insert(0,str(C))
import estimate_em as est
from common_em import LEGAL,TRUTH,save,load,case,save_csv,read_csv
import numpy as np
from numpy.linalg import norm
N=1000; multipliers=[.5,1.,2.]; freqs=[1.,2.5,4.]; boards=['wall','slot','shift']
def noise(ix,stream,shape):
    ss=np.random.SeedSequence(20261216,spawn_key=tuple(ix)+(stream,))
    rng=np.random.default_rng(ss)
    zz=(rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2.)
    zz[...,1,0]=zz[...,0,1]
    return zz
def path(ix):return W/('p_%d%d%d%d.npz'%ix)
def run(ix):
    fi,mi,phase,geom=ix
    start=time.perf_counter();cpu=time.process_time()
    oid=case('vertical',freqs[fi],boards[geom]);out=path(ix)
    if out.exists():return
    z=load(LEGAL/(oid+'.npz'))
    w=z['clean']+multipliers[mi]*1e-4*noise(ix,0,(N,6,2,2))
    arr=dict((s,np.full((N,2,2),np.nan+0j)) for s in ['U','hold_p','hold_q'])
    status=np.full(N,'failed',dtype='U18')
    stats=np.full((N,6),np.nan);err=[]
    for i in range(N):
        z['sim']=w[i]
        try:
            ep,meta=est.estimate(z,'sim','multi')
            for k in arr:arr[k][i]=ep[k]
            status[i]=meta['root_status']
            stats[i]=[meta[k] for k in ('steps','trials','failed_seeds','passive_count','seed_id','fit_pct')]
        except (np.linalg.LinAlgError,ArithmeticError,AssertionError,StopIteration,TypeError,ValueError) as e:
            err.append([i,repr(e)])
    save(out,ix=ix,status=status,stats=stats,training=w,**arr,errors=json.dumps(err),
         elapsed=time.perf_counter()-start,cpu=time.process_time()-cpu,
         rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
    print('sealed',ix,oid,round(time.perf_counter()-start,3),np.unique(status,return_counts=True),flush=True)
def phases(i):
    return list(itertools.product(range(3),range(3),[i],range(3 if i else 1)))
def lock(i):
    assert all(path(ix).is_file() for ix in phases(i))
    (W/f'phase{i}.json').write_text(json.dumps(dict(files=[path(ix).name for ix in phases(i)],n=N,phase=i)))
def pct(pred,obs):return 100*norm(pred-obs,axis=(-1,-2))/norm(obs,axis=(-1,-2))
def get(ix):
    fi,mi,phase,geom=ix
    assert (W/f'phase{phase}.json').exists()
    oid=case('vertical',freqs[fi],boards[geom]);truth=load(TRUTH/(oid+'.npz'))
    a=load(path(ix));ok=a['status']=='unique'
    U=est.solve(est.I+truth['bare'],est.I-truth['bare'])
    scores={'U':pct(a['U'],U)}
    for channel,s in enumerate('pq',1):
        k='hold_'+s
        scores[s]=pct(a[k],truth[k]+1e-4*multipliers[mi]*noise(ix,channel,(N,2,2)))
        scores[s+'0']=pct(a[k],truth[k])
    return a,ok,scores,dict(ghz=freqs[fi],scale=multipliers[mi],layout=boards[geom],parent=oid+'__clean',n=N,
         unique=int(ok.sum()),multiple=int(sum(a['status']=='multiple')),nonpassive=int(sum(a['status']=='nonpassive')),failed=int(sum(a['status']=='failed')))
def quant(a,q):
    if not len(a):return np.nan
    return float(np.quantile(a,q))
def limits():
    rows=[]
    for ix in phases(0):
        a,ok,scores,row=get(ix)
        for k in ['p','q','p0','q0']:
            row[k+'_q99_pct']=quant(scores[k][ok],.99)
            row[k+'_q99_all_decoded_pct']=quant(scores[k][np.isfinite(scores[k])],.99)
        rows.append(row)
    save_csv(W/'null.csv',rows);save_csv(D/'C2_null.csv',rows)
def wilson(cnt,n=N,z=1.959963984540054):
    p=cnt/n;d=1+z*z/n;c=(p+z*z/(2*n))/d
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,c-h),min(1.,c+h)
def report():
    cut={(float(r['ghz']),float(r['scale'])):r for r in read_csv(W/'null.csv')}
    rates=[];cost=[];orig=[];details=[]
    for ix in phases(0)+phases(1):
        a,ok,scores,row=get(ix)
        st=a['stats']
        cost.append(dict(**row,phase=ix[2],wall_s=float(a['elapsed']),cpu_s=float(a['cpu']),worker_peak_mib=float(a['rss']),
          selected_steps=np.nansum(st[:,0]),selected_trials=np.nansum(st[:,1]),selected_rejected=np.nansum(st[:,1]-st[:,0]),failed_seeds=np.nansum(st[:,2])))
        save(W/('metrics_%d%d%d%d.npz'%ix),**scores)
        if not ix[2]:continue
        for key in ['p','q','p0','q0']:
            col=cut[row['ghz'],row['scale']]
            t=float(col[key+'_q99_pct'])
            count=int(np.sum(ok&(scores[key]>t)))
            l,h=wilson(count)
            extra=float(col[key+'_q99_all_decoded_pct'])
            rates.append(dict(**row,plane=key[0],validation_noise=int(len(key)==1),threshold_pct=t,
                hits=count if np.isfinite(t) else 'NA',rate=count/N if np.isfinite(t) else 'NA',
                lo=l if np.isfinite(t) else 'NA',hi=h if np.isfinite(t) else 'NA',
                rate_conditional=count/ok.sum() if ok.any() and np.isfinite(t) else 'NA',
                median_pct=quant(scores[key][ok],.5),q95_pct=quant(scores[key][ok],.95),
                U_med_pct=quant(scores['U'][ok],.5),U_q95_pct=quant(scores['U'][ok],.95),
                all_decoded_rate=float(np.sum(scores[key]>extra)/N),all_decoded_threshold_pct=extra,
                all_decoded_median_pct=np.nanmedian(scores[key]),U_all_decoded_med_pct=np.nanmedian(scores['U'])))
    for r in read_csv(C/'reference.csv'):
        if r['grid'] not in ('fine','vertical') or r['layout'] not in boards:continue
        for view in ('clean','noisy'):
            name=r['observation_id'].split('__')[0];z=load(LEGAL/(name+'.npz'))
            result,meta=est.estimate(z,view,'multi');a=load(TRUTH/(name+'.npz'))
            u=est.solve(est.I+a['bare'],est.I-a['bare'])
            stat=dict(y_pct=pct(result['U'],u),**{k+'_pct':pct(result[k],a[k]) for k in ['hold_p','hold_q']})
            orig.append(dict(id=name+'__'+view,grid=r['grid'],status=meta['root_status'],**stat,
              max_abs_delta_pct=max(abs(v-float(r[('noisy_' if view=='noisy' else '')+k])) for k,v in stat.items())))
    save_csv(D/'C2_reference.csv',orig);save_csv(D/'C2_rates.csv',rates);save_csv(D/'C2_cost.csv',cost)
    print('Old max absolute error in percentage points',max(r['max_abs_delta_pct'] for r in orig))
if __name__=='__main__':
    W.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    if 'report' not in sys.argv:
        for phase in (0,1):
            if phase:assert (W/'null.csv').exists()
            with ProcessPoolExecutor(max_workers=int(os.getenv('C2_WORKERS','2'))) as pool:list(pool.map(run,phases(phase)))
            lock(phase)
            if not phase:limits()
            print('phase',phase,time.perf_counter()-start,flush=True)
    report(); print('done',time.perf_counter()-start)
