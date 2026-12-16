"""Separate cost audit on locked samples. Count rejected trials of ALL five initializations."""
from c2_noise import *
def audit(ix):
    t=time.perf_counter();c=time.process_time()
    a=load(path(ix));fi,mi,k,j=ix
    d=load(LEGAL/(case('vertical',freqs[fi],boards[j])+'.npz'))
    orig=est.refine;wave=est.wave;meta=[]
    def track(*args,**kw):
        M,f,r=orig(*args,**kw);meta.append([r['steps'],r['trials']])
        return M,f,r
    sizes=[0,0]
    def count(M,y):
        sizes[0]+=1;sizes[1]+=len(y) if y.ndim==3 else 1
        return wave(M,y)
    est.refine=track;est.wave=count;err=0.
    try:
        for i in range(N):
            d['sim']=a['training'][i]
            v,r=est.estimate(d,'sim','multi')
            assert r['root_status']==a['status'][i]
            err=max([err]+[float(norm(a[z][i]-v[z])) for z in ('hold_p','hold_q','U')])
    finally:est.refine=orig;est.wave=wave
    assert err<1e-8 and len(meta)==5*N
    steps,trials=np.sum(meta,axis=0)
    return dict(freq=freqs[fi],scale=multipliers[mi],phase=k,layout=boards[j],n=N,starts=len(meta),
      wave_calls=sizes[0],two_port_blocks=sizes[1],gn_accept=steps,gn_trials=trials,rejects=trials-steps,
      endpoint_max_abs=err,elapsed_s=time.perf_counter()-t,cpu_s=time.process_time()-c,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
if __name__=='__main__':
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(audit,phases(0)+phases(1)))
    save_csv(D/'C2_all_starts.csv',rows)
    print('full replay',time.perf_counter()-started,max(r['endpoint_max_abs'] for r in rows))
