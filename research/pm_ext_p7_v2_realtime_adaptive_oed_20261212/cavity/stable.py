"""Numerically stable full nonlinear objective differences for the remaining failed endpoint."""
from common import *
from local_metrics import fields
from terminal import evaluate,kkt,TOL,inf,quadratic
from polish import free_indices,residual_hessian,final_path
from scipy.linalg import eigvalsh
from math import fsum
from expanded_run import verify_expanded
import scoring,paired,roundoff
def exact_change(model,P,x,x1,gamma,y,sigma):
    e0,z0,_=fields(model.model,x)
    e1,z1,_=fields(model.model,x1)
    z0=z0+model.offset;z1=z1+model.offset
    s0=z_to_s(z0)[0];s1=z_to_s(z1)[0]
    dx=x1-x
    m=model.model
    deltaZ=(-m.gain*m.voxel*m._beta)*(e0.T@(np.repeat(dx,3)[:,None]*e1))
    deltaS=2*np.linalg.solve(z0+np.eye(12),deltaZ)@np.linalg.inv(z1+np.eye(12))
    L0=load_transfer(s0,ACTIVE4,gamma)
    L1=load_transfer(s1,ACTIVE4,gamma)
    deltaF=L0.transpose(0,2,1)@deltaS@L1
    r=realwave(load(s0,ACTIVE4,gamma)[0]-y)/sigma[:,None]
    dr=realwave(deltaF)/sigma[:,None]
    delta=fsum(np.r_[(r*dr).ravel(),.5*(dr**2).ravel(),dx*(P@x),.5*dx*(P@dx)])
    e=float(abs(load(s0,ACTIVE4,gamma)[0]+deltaF-load(s1,ACTIVE4,gamma)[0]).max())
    assert e<1e-11
    return delta,e
def refine(work):
    root=work/'ensemble'
    verify_expanded(root)
    note=roundoff.verify_extra(root)
    pub=read(work/'public.npz')
    newdir=root/'stable';newdir.mkdir(exist_ok=True)
    if (newdir/'seal.json').exists():return
    todo=[name for name,s in note['cases'].items() if not s['success']]
    report=dict(started=now(),cases={},contract=hashfile(HERE/'ensemble/STABLE_ZH.md'))
    if todo:
        model=build_model(CONFIG,pub)
        hold=Holdouts(CONFIG,read(work/'prediction_geometry.npz'))
    for name in todo:
        run=read(root/'scans'/(name+'.npz'))
        fit=read(final_path(root,name))
        receipt=json.loads(str(fit['receipt']))
        original=receipt.copy()
        x=fit['x'];x0=x.copy();state=Verified(model)
        P=pub['prior'];gamma=pub['gamma'][run['code_ids']];y=run['train'];sigma=run['sigma']
        t=perf_counter();c=process_time()
        def ev(current):return evaluate(state,current,P,gamma,y,sigma)
        F,g,H,w,S,misfit=ev(x)
        records=[]
        for i in range(12):
            if kkt(x,g)<=TOL:break
            ids=free_indices(x,g)
            Q=H[np.ix_(ids,ids)]+residual_hessian(model,x,ids,gamma,w-y,sigma)
            mu=max(.02-float(eigvalsh(Q,subset_by_index=[0,0],check_finite=False)[0]),0.)
            z=x.copy()
            z[ids]=quadratic(Q+mu*np.eye(len(Q)),g[ids],x[ids])[0]
            p=z-x
            accepted=False
            for j in range(24):
                a=.5**j
                candidate=x+a*p
                dx=candidate-x
                if inf(dx)>1e-6:continue
                slope=float(g@dx)
                if slope>=0:break
                delta,check=exact_change(model,P,x,candidate,gamma,y,sigma)
                value,gg,HH,ww,ss,data=ev(candidate)
                if delta<1e-4*slope:
                    xx,weights=np.polynomial.legendre.leggauss(9)
                    integral=.5*sum(b*(ev(x+.5*(1+r)*dx)[1]@dx) for r,b in zip(xx,weights))
                    assert integral<0 and abs(delta-integral)<.01*abs(delta)
                    records.append(dict(index=i+1,unscaled_step=inf(p),step=inf(dx),factor=a,
                                        previous_kkt=kkt(x,g),next_kkt=kkt(candidate,gg),
                                        stable_delta=delta,direct_delta=value-F,gradient_integral=integral,
                                        relative_difference=abs(delta-integral)/abs(delta),
                                        wave_identity_max=check,slope=slope))
                    x,F,g,H,w,S,misfit=candidate,value,gg,HH,ww,ss,data
                    accepted=True
                    break
            if not accepted:break
        elapsed=perf_counter()-t;cpu=process_time()-c
        at=perf_counter();ac=process_time()
        h1,h2=hold.waves(x.tobytes())
        receipt.update(fit_s=receipt['fit_s']+elapsed,fit_cpu_s=receipt['fit_cpu_s']+cpu,
                       predict_s=receipt['predict_s']+perf_counter()-at,predict_cpu_s=receipt['predict_cpu_s']+process_time()-ac,
                       objective=F,objective_data_sse=misfit,nfev=receipt['nfev']+state.calls,
                       accepted=receipt['accepted']+len(records),fit_success=kkt(x,g)<=TOL,kkt=kkt(x,g),
                       stop='stable Maxwell objective difference',
                       max_residual=max(receipt['max_residual'],state.max_residual),
                       max_reciprocity=max(receipt['max_reciprocity'],state.max_reciprocity))
        dest=newdir/(name+'.npz')
        write_npz(dest,x=x,S=S,pred=w,h1=h1,h2=h2,gradient=g,receipt=json.dumps(receipt))
        report['cases'][name]=dict(steps=records,hash=hashfile(dest),KKT_initial=original['kkt'],
                                   KKT_final=receipt['kkt'],overall_delta_x=inf(x-x0),elapsed_s=elapsed)
        progress(report['cases'][name])
    report['time']=now()
    write_json(newdir/'seal.json',report)
def score(work,out):
    root=work/'ensemble';base=out/'ensemble'
    newdir=root/'stable'
    seal=json.loads((newdir/'seal.json').read_text())
    if not seal['cases']:return
    pub=read(work/'public.npz')
    model=build_model(CONFIG,pub)
    hold=Holdouts(CONFIG,read(work/'prediction_geometry.npz'))
    data=paired.rows(base/'objects.csv')
    delta=[];supp=[]
    for name,report in seal['cases'].items():
        dest=newdir/(name+'.npz')
        assert hashfile(dest)==report['hash']
        fit=read(dest)
        run=read(root/'scans'/(name+'.npz'))
        r=next(r for r in data if r['observation_id']==name)
        alt=r.copy()
        alt.update(json.loads(str(fit['receipt'])))
        alt.update(scoring.independent_fit(pub,fit,run,model,hold))
        truth=read(work/'vault'/(r['target']+'.npz'))
        alt.update(scoring.materials(fit['x'],truth))
        alt['end_to_end_s']=float(alt['charged_s'])+alt['fit_s']+alt['predict_s']
        inv=read(work/'instrument'/(r['target']+'.npz'))
        gamma=hardware_loads(run['codes'],ron=2,loss=1,tolerance=inv['tol'])
        clean=load(inv['S'],ACTIVE4,gamma)[0]
        blank=load(pub['s0'],ACTIVE4,gamma)[0]
        scoring.pair_metrics(alt,'train',upper(fit['pred']),upper(run['train']),upper(clean),upper(blank),np.sqrt(2)*rms(run['thermal']))
        for label in ('h1','h2'):
            f=upper if label=='h2' else np.asarray
            scoring.pair_metrics(alt,label,f(fit[label]),f(truth[label+'_raw']),f(truth[label+'_clean']),
                                 f(truth[label+'_empty']),np.sqrt(2)*HOLDOUT_SIGMA)
            alt[label+'_contrast_relative']=alt[label+'_noisy_contrast_relative']
            alt[label+'_sigma']=alt[label+'_noisy_over_sigma']
            alt[label+'_clean_sigma']=alt[label+'_clean_over_sigma']
        for m in ('kkt','replay_kkt',*paired.PRIMARY,'iou_30','core_ratio','centroid_error','fpr','fdp'):
            delta.append(dict(observation_id=name,metric=m,original=r[m],recomputed=alt[m],difference=float(alt[m])-float(r[m])))
        supp.append(alt)
    save_csv(base/'stable_delta.csv',delta)
    save_csv(base/'stable_objects.csv',supp)
    (base/'stable_check.json').write_bytes((newdir/'seal.json').read_bytes())
    original=paired.rows(out/'objects.csv')
    if (out/'objects_roundoff.csv').exists():original+=paired.rows(out/'objects_roundoff.csv')
    lookup=paired.index(original+data+paired.rows(base/'stable_objects.csv'))
    plan=[(r['arm'],int(r['k']),r['ref_arm'],int(r['ref_k'])) for r in paired.rows(base/'contrasts.csv')]
    compact,_=paired.summarize(lookup,plan)
    save_csv(base/'stable_contrasts.csv',compact)
if __name__=='__main__':
    work=WORK if len(sys.argv)<2 else Path(sys.argv[1])
    refine(work)
    score(work,HERE if len(sys.argv)<3 else Path(sys.argv[2]))
