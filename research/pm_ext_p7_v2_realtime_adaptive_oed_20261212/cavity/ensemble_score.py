"""Independent particle-library reconstruction, all-code greedy and all endpoint checks."""
from common import *
from ensemble_run import jobs_new,ARM_SET
from expanded_run import verify_expanded
from particles import generate_particles,M,RANK
from score import pair_metrics
from scipy.special import softmax
import paired,polish,roundoff,scoring,control
def library_rebuild(dst,pub,model):
    source=dst/'library.npz'
    if source.exists():
        assert hashfile(source)==json.loads((dst/'library.json').read_text())['sha256']
        raw=read(source)
        if not (dst/'dictionary.npz').exists():
            write_npz(dst/'dictionary.npz',x=raw['x'],Z=raw['Z'],B=raw['B'])
    reduced=read(dst/'dictionary.npz')
    x=generate_particles()
    np.testing.assert_allclose(x,reduced['x'],atol=1e-11)
    W=[]
    for xx in x:
        s=z_to_s(model.forward(xx)[0])[0]
        W.append(realwave(load(s,ACTIVE4,pub['gamma'])[0])-pub['wave0'])
    W=np.asarray(W).transpose(1,0,2)
    if source.exists():np.testing.assert_allclose(W,raw['W'],atol=1e-11)
    Z=reduced['Z'];B=reduced['B']
    delta=W-W.mean(1,keepdims=True)
    B0=np.einsum('kmo,ms->kos',delta,Z,optimize=True)/M
    np.testing.assert_allclose(B,B0,rtol=1e-7,atol=1e-12)
    H=B.swapaxes(1,2)@B
    return dict(x=x,Z=Z,B=B,H=H,W=W)

def posterior(lib,pub,snr,ids,dwell,n,raw,alpha):
    if raw is None:
        p=np.ones(M)/M
    else:
        y=realwave(raw)-pub['wave0'][ids[:n]]
        var=predict_sigma(snr,dwell[:n])**2
        sse=sum(((lib['W'][i]-r)**2).sum(1)/v for i,r,v in zip(ids[:n],y,var))
        p=softmax(-.5*alpha*sse)
        if alpha<1:
            assert abs(1/np.dot(p,p)-32)<1e-4
    w=.98*p+.02/M
    zz=lib['Z'];center=w@zz
    cov=(zz.T*w)@zz-np.outer(center,center)
    precision=np.linalg.inv(cov)
    for j,i in enumerate(ids):
        precision+=lib['H'][i]*(1-alpha if j<n else 1)/predict_sigma(snr,dwell[j])**2
    extra=lib['H']/predict_sigma(snr,t0(24))**2
    used=list(ids)
    reference=pub[f'empty_{snr}_24']
    ld0=np.linalg.slogdet(precision)[1]
    for j in range(4):
        if j==0:i=next(int(v) for v in reference if v not in used)
        else:
            _,values=np.linalg.slogdet(precision[None]+extra)
            values[used]=-np.inf
            i=int(np.argmax(values))
        used.append(i)
        precision+=extra[i]
    gain=np.linalg.slogdet(precision)[1]-ld0
    return np.asarray(used[-4:]),w,w@lib['x'],gain

def verify_static(plans,pub,lib):
    for snr in SNRS:
        for arm in ('uniform','p_static'):
            ids=np.asarray(plans[str(snr)][arm]['ids'])
            assert np.array_equal(ids[:4],pub[f'empty_{snr}_24'][:4])
            for n in range(4,24,4):
                prev=ids[:n];d=np.full(n,t0(24))
                if arm=='uniform':
                    blank=load(pub['s0'],ACTIVE4,pub['gamma'][prev])[0]
                    new,_,_,_,weight,_=control.decide(pub,prev,np.empty(0,dtype=int),blank,d,snr,24,'serial')
                    np.testing.assert_allclose(weight,np.ones(216)/216,atol=1e-10)
                else:
                    new=posterior(lib,pub,snr,prev,d,n,None,0.)[0]
                np.testing.assert_array_equal(new,ids[n:n+4])
def compare(out,main):
    original=paired.rows(main/'objects.csv')
    if (main/'objects_roundoff.csv').is_file():original+=paired.rows(main/'objects_roundoff.csv')
    arms=paired.rows(out/'objects.csv')
    by=paired.index(original+arms)
    plan=[(a,24,b,24) for a in ('uniform','p_static','p_serial','p_async') for b in ('empty','fi')]
    plan.extend((a,24,b,24) for a,b in (
        ('serial','uniform'),('pathzero','uniform'),('serial','pathzero'),('p_serial','p_static'),
        ('p_async','p_static'),('p_serial','serial'),('p_async','async'),('p_serial','uniform'),
        ('p_async','uniform')))
    compact,individual=paired.summarize(by,plan)
    save_csv(out/'contrasts.csv',compact);save_csv(out/'pairs.csv',individual)
    timings=paired.rows(out/'rounds.csv')
    table=[]
    for arm in ('p_serial','p_async','all'):
        q=[r for r in timings if r['arm']==arm or arm=='all']
        a=dict(arm=arm,n=len(q),hidden=sum(r['hidden']=='True' for r in q),
               over15=sum(float(r['decision_s'])>=.015 for r in q),over10rank=sum(float(r['rank_s'])>=.010 for r in q))
        for field in ('decision_s','cpu_s','rank_s','posterior_s','alpha','ess','initial_rel_l2','roi_boost'):
            a.update({field+'_'+name:v for name,v in zip(('min','median','p95','max'),np.percentile([float(r[field]) for r in q],[0,50,95,100]))})
        table.append(a)
    save_csv(out/'latency.csv',table)
    common=[]
    for target in NAMES:
        for snr in SNRS:
            for arm,base in (('serial','uniform'),('p_serial','p_static'),('p_async','p_static')):
                npre=8 if arm=='p_async' else 4
                def codes(t,a):return np.fromstring(by[t,snr,24,a]['code_ids'],sep=' ',dtype=int)
                a=codes(target,arm)[npre:];b=codes(target,base)[npre:]
                chosen=a.reshape(-1,4)[:,1:].ravel()
                similarity=np.mean([len(set(chosen)&set(codes(t,arm)[npre:].reshape(-1,4)[:,1:].ravel()))/len(chosen) for t in NAMES if t!=target])
                common.append(dict(target=target,snr=snr,arm=arm,ref=base,n_feedback=len(a),
                                   n_shared_slots=(a==b).sum(),n_common_codes=len(set(a)&set(b)),
                                   mean_other_focus_overlap=similarity))
    save_csv(out/'overlap.csv',common)

def score_ensemble(work,main):
    t=perf_counter()
    out=main/'ensemble';out.mkdir(exist_ok=True,parents=True)
    dst=work/'ensemble'
    verify_expanded(dst);roundoff.verify_extra(dst)
    pub=read(work/'public.npz')
    model=build_model(CONFIG,pub);hold=Holdouts(CONFIG,read(work/'prediction_geometry.npz'))
    lib=library_rebuild(dst,pub,model)
    plans=json.loads((dst/'static_paths.json').read_text())
    verify_static(plans,pub,lib)
    rows=[];rounds=[]
    for target in NAMES:
        truth=read(work/'vault'/(target+'.npz'));instr=read(work/'instrument'/(target+'.npz'))
        source=read(work/'diagnostics'/(target+'.npz'))
        J=transfer_jac(instr['S'],source['dS_piecewise'],hardware_loads(pub['codes'],ron=2,loss=1,tolerance=instr['tol']))
        for spec in [s for s in jobs_new() if s[0]==target]:
            _,snr,k,arm=spec;name=key(*spec)
            scan=read(dst/'scans'/(name+'.npz'))
            p=dst/'roundoff'/(name+'.npz')
            fit=read(p if p.exists() else polish.final_path(dst,name))
            row=dict(target=target,arm=arm,snr=snr,k=k,budget_s=12,integrated_check=p.exists(),**json.loads(str(fit['receipt'])))
            row.update(json.loads(str(scan['receipt'])))
            assert row['arm']==arm
            copy=row.copy()
            empty=read(work/'scans'/(key(target,snr,k,'empty')+'.npz'))
            if arm in ('p_serial','p_async'):
                copy['arm']=arm.replace('p_','')
                posterior_w=scan['weight']
                scan['weight']=scan['means']/scan['means'].sum(1,keepdims=True)
                chart=pub
            else:
                copy['arm']='empty'
                expected=(read(work/'scans'/(key(target,snr,k,'serial')+'.npz'))['code_ids']
                          if arm=='pathzero' else np.array(plans[str(snr)][arm]['ids']))
                chart={**pub,f'empty_{snr}_24':expected}
            clean,blank,diff,logs=scoring.audit_scan(chart,instr,empty,scan,source,copy,truth,name)
            ids=scan['code_ids']
            for j,r in enumerate(logs):
                n=r['observed'];s=r['scheduled']
                next_ids,w,x,gain=posterior(lib,pub,snr,ids[:s],scan['dwell'][:s],n,scan['train'][:n],r['alpha'])
                assert np.array_equal(next_ids,ids[s:s+4])
                err=np.max(abs(posterior_w[j]-w))
                assert err<1e-8 and abs(gain-r['gain'])<1e-6
                np.testing.assert_allclose(scan['means'][j],x,atol=1e-10)
                r.update(arm=arm,weight_error=err,gain_error=abs(gain-r['gain']))
                rounds.append(r)
            row.update(acquisition_replay_max=diff,continued='continuation_nfev' in row)
            row.update(scoring.independent_fit(pub,fit,scan,model,hold))
            row.update(scoring.materials(fit['x'],truth))
            row.update(scoring.fisher(pub,truth,source,J,ids,scan['thermal'],scan['sigma'],k,snr,row))
            row.update(thermal_sigma_rms=rms(scan['thermal']),end_to_end_s=row['charged_s']+row['fit_s']+row['predict_s'],
                       h1_count=8,h2_count=80,code_ids=' '.join(map(str,ids)))
            pair_metrics(row,'train',upper(fit['pred']),upper(scan['train']),upper(clean),upper(blank),np.sqrt(2)*row['thermal_sigma_rms'])
            for field in ('h1','h2'):
                f=upper if field=='h2' else np.asarray
                pair_metrics(row,field,f(fit[field]),f(truth[field+'_raw']),f(truth[field+'_clean']),
                             f(truth[field+'_empty']),np.sqrt(2)*HOLDOUT_SIGMA)
                row[field+'_contrast_relative']=row[field+'_noisy_contrast_relative']
                row[field+'_sigma']=row[field+'_noisy_over_sigma']
                row[field+'_clean_sigma']=row[field+'_clean_over_sigma']
            rows.append(row)
        progress('ensemble checked '+target)
    assert len(rows)==100 and len(rounds)==180
    save_csv(out/'objects.csv',rows);save_csv(out/'rounds.csv',rounds)
    compare(out,main)
    audit=dict(n=len(rows),n_converged=sum(r['converged'] for r in rows),
               n_on_time=sum(r['acquisition_ok'] for r in rows),n_steps=len(rounds),wall_s=perf_counter()-t,
               max_weight_error=float(max(r['weight_error'] for r in rounds)),
               max_gain_error=float(max(r['gain_error'] for r in rounds)))
    for field in ('max_residual','max_reciprocity','replay_kkt','replay_train_max','replay_h1_max',
                  'replay_h2_max','acquisition_replay_max'):
        audit['max_'+field]=float(max(r[field] for r in rows))
    write_json(out/'audit.json',audit)
    for name in ('library.json','static_paths.json','input_receipt.json'):
        (out/name).write_bytes((dst/name).read_bytes())
    progress(audit)
if __name__=='__main__':
    score_ensemble(WORK if len(sys.argv)<2 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
