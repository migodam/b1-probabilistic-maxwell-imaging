"""Post-score S03 control. The seed requires an extra 24-code acquisition."""
from study import *
from assess import verify_all,metrics,result
from io_utils import save
from run_open import held,digest
from concurrent.futures import ProcessPoolExecutor
import converge as cv,refine
NAME='sparse_03'
def one(job):
    s,b=job
    a=NAME,s,24,b
    base=result(a)
    audit_wall=0.
    src=result((NAME,s,24,'wire'))
    x=src['x']
    args=(base['input_codes'],base['input_y'],base['input_sigma'],held())
    seed=dict(**cv._input(*args),x=x,x_ref=x,x40=x,next_mu=.03,converged=False,simd=os.environ.get('P7_SIMD','0')=='1')
    out=W/'postfit'/key(*a)
    z=seed;extra=0;total_mvp=0
    for n in range(1,6):
        p=out/f'trial_{n}.npz';q=out/f'audit_{n}.npz'
        if p.exists():z=load(p)
        else:
            if n<=2:z=cv.fit(*args,resume=z,max_trials=100)
            else:z=refine.refine(*args,z,max_trials=80)
            write_npz(p,**z)
        if not q.exists():write_npz(q,**cv.audit(*args,z),sha256=digest(p))
        cert=load(q)
        assert str(cert['sha256'])==digest(p)
        audit_wall+=float(cert['wall_s'])
        extra+=cert['cpu_s'];total_mvp+=cert['mvp']
        print(s,b,n,float(z['objective']),int(z['nfev']),bool(cert['converged']),flush=True)
        if not refine.needed(z,cert):break
    wall=float(z['setup_s']+z['fit_s']+z['predict_s'])+audit_wall
    truth=load(source(NAME)/'vault'/(NAME+'.npz'))
    r=dict(target=NAME,snr=s,arm=b,k=24,seed='wire',segments=n,nfev=int(z['nfev']),
           start=float(z['trace_cost'][0]),from_default=float(base['objective']),from_extra=float(z['objective']),
           ratio=float(z['objective']/base['objective']),converged=not refine.needed(z,cert),
           kkt=cert['kkt'],step=cert['model_step'],drop=cert['model_drop_bound'],audit_ok=cert['audit_ok'],
           total_cpu_s=float(z['cpu_s']+extra),total_mvp=int(total_mvp+z['mvp']),run_wall_s=wall)
    for t,j in [('default',base),('extra',z),('seed',src)]:
        m,_=metrics(NAME,s,j,truth)
        for f in ('rel_l2','core_ratio','fpr','iou_30','h1_noisy_contrast_relative','h2_noisy_contrast_relative'):r[t+'_'+f]=m[f]
    return r
if __name__=='__main__':
    verify_all()
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows=list(ex.map(one,[(s,b) for s in SNRS for b in ['empty','serial_native']]))
    save(EV/'restart.csv',rows)
