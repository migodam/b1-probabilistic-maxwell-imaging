"""Offline audit only. Refuses to score unclosed batches."""
from settings import WORK,RESULTS,np,json,table
from collections import Counter
from math import comb

F=np.linspace(.5,4,141)
CONDS=['gauss0','gauss1','gauss2','gauss3','jump1','jump2','jump3','jump4','shift','mixed']
FAULTS=CONDS[4:]
TRUTH_NAMES=['clean','phase','shift','mixed']
def group(shift,jump):
    return ('mixed' if jump else 'shift') if shift else ('phase' if jump else 'clean')
def norm(x):
    return np.linalg.norm(x,axis=(-2,-1))
def med(rows,key):
    return float(np.median([r[key] for r in rows]))
def sign_p(up,down):
    n=up+down
    return min(1.,2*sum(comb(n,i) for i in range(min(up,down)+1))/(2**n))
def roc(name,labels,scores):
    y=np.asarray(labels,dtype=bool).ravel()
    z=np.asarray(scores,dtype=float).ravel()
    assert z.shape==y.shape and np.isfinite(z).all()
    # Collapse ties before trapezoidal integration (equal scores get half credit).
    order=np.argsort(-z,kind='stable')
    u=z[order]
    ends=np.r_[np.flatnonzero(np.diff(u)!=0),len(u)-1]
    hits=y[order].cumsum()[ends]
    tpr=np.r_[0,hits/y.sum()]
    fpr=np.r_[0,(1+ends-hits)/(~y).sum()]
    auc=float(np.sum((tpr[:-1]+tpr[1:])*.5*np.diff(fpr)))
    pred=z>1
    report=dict(task=name,positive=int(y.sum()),negative=int((~y).sum()),auc=auc,
                TP=int((pred&y).sum()),FP=int((pred&~y).sum()),FN=int((~pred&y).sum()),TN=int((~pred&~y).sum()))
    rows=[dict(task=name,fpr=f,tpr=t) for f,t in zip(fpr,tpr)]
    return report,rows

def measure(d,r,m,v):
    q=d[m+'_q']; X=d[m+'_X']
    qt,bg,xt=(v[k] for k in ('q','bg','x'))
    assert q.shape==qt.shape and X.shape==xt.shape
    dn=norm(qt-bg)
    qerr=100*norm(q-qt)/dn
    xerr=100*norm(X-xt)/norm(xt)
    j=qerr.argmax()
    is_vf=m in ('adaptive','fixedVF')
    fd=(d['front_s']+d[m+'_fit_s']+d[m+'_held_s'])
    stop=d[m+'_status']
    roots,valid=d['roots'],d['valid']
    truth_idx=np.where(valid,norm(roots-qt[:,None]),np.inf).argmin(axis=1)
    multi=valid.sum(axis=1)>1
    return dict(id=r['id'],object=r['object'],obs=r['observation_id'],condition=r['condition'],method=m,
                q_peak=float(qerr.max()),q_peak_GHz=F[j],q_abs=norm(q-qt)[j],q_den=dn[j],
                q_grid_mean=float(np.mean(qerr)),q_rms=float(np.sqrt(np.mean(qerr**2))),
                q_mse=float(np.mean(qerr**2)),q_pass=int(qerr.max()<5),q_bad=int(np.sum(qerr>=5)),
                x_peak=float(xerr.max()),x1=float(xerr[0].max()),x2=float(xerr[1].max()),x3=float(xerr[2].max()),
                x_rms=float(np.sqrt(np.mean(xerr**2))),x_mse=float(np.mean(xerr**2)),
                min_real=float(np.linalg.eigvalsh((q+q.swapaxes(-2,-1).conj())*.5).min()),
                enumerated_multi=int(multi.sum()),selected_wrong=int(np.sum((d[m+'_pick']!=truth_idx)&multi)),
                n_cap=int((stop==0).sum()),n_tol=int((stop==1).sum()),n_reject=int((stop==2).sum()),
                max_steps=int(d[m+'_steps'].max()),wall_s=fd[0],cpu_s=fd[1],
                ab_wall=d['front_s'][0],ab_cpu=d['front_s'][1],fit_wall=d[m+'_fit_s'][0],
                fit_cpu=d[m+'_fit_s'][1],predict_wall=d[m+'_held_s'][0],predict_cpu=d[m+'_held_s'][1])

def aggregate(rows,methods):
    by={(r['object'],r['condition'],r['method']):r for r in rows}
    assert len(by)==len(rows)
    summary=[]
    for condition in CONDS:
        for m in methods:
            g=[by[i,condition,m] for i in range(12)]
            s=dict(condition=condition,method=m,n=12,q_pass=sum(r['q_pass'] for r in g),
                   n_bad=sum(r['q_bad'] for r in g),nonpassive=sum(r['min_real']<=0 for r in g),
                   wrong=sum(r['selected_wrong'] for r in g),cap=sum(r['n_cap'] for r in g),reject=sum(r['n_reject'] for r in g))
            for key in ['q_peak','q_rms','x_peak','x1','x2','x3','x_rms','fit_wall','fit_cpu','wall_s','cpu_s']:
                s[key+'_median']=med(g,key)
                s[key+'_max']=max(r[key] for r in g)
            summary.append(s)
    table('summary.csv',summary)
    noise=[]
    for i in range(12):
        for m in methods:
            g=[by[i,s,m] for s in CONDS[:4]]
            a=[by[i,s,'adaptive'] for s in CONDS[:4]]
            r=dict(object=i,baseline=m,q_all_pass=int(all(u['q_pass'] for u in g)))
            for key in ['q','x']:
                col=key+'_mse'
                r[col]=np.mean([u[col] for u in g])
                r[key+'_efficiency']=r[col]/np.mean([u[col] for u in a])
            noise.append(r)
    table('thermal.csv',noise)
    eff=[]
    for m in methods:
        g=[u for u in noise if u['baseline']==m]
        r=dict(baseline=m,q_all_pass=sum(u['q_all_pass'] for u in g))
        for key in ['q','x']:
            vals=[u[key+'_efficiency'] for u in g]
            r[key+'_eff_min']=min(vals);r[key+'_eff_med']=float(np.median(vals))
            r[key+'_eff_pass']=sum(s>.97 for s in vals)
        eff.append(r)
    table('thermal_summary.csv',eff)
    def both(i,cond,m):
        a=by[i,cond,'adaptive']; b=by[i,cond,m]
        return all(a[k]<b[k] for k in ('q_peak','x_peak'))
    def all_ports(i,cond,m):
        a=by[i,cond,'adaptive']; b=by[i,cond,m]
        return all(a[k]<b[k] for k in ('q_peak','x1','x2','x3'))
    contrasts=[]
    stat=[]
    for m in methods:
        if m=='adaptive':continue
        for cond in CONDS:
            g=[]
            for i in range(12):
                a=by[i,cond,'adaptive']; b=by[i,cond,m]
                row=dict(object=i,condition=cond,baseline=m,joint=int(both(i,cond,m)),all_ports=int(all_ports(i,cond,m)))
                for k in ['q_peak','x_peak','x1','x2','x3','q_rms','x_rms']:
                    row[k+'_diff']=a[k]-b[k];row[k+'_ratio']=a[k]/b[k]
                g.append(row)
            contrasts.extend(g)
            out=dict(condition=cond,baseline=m,n=12,joint=sum(r['joint'] for r in g),all_ports=sum(r['all_ports'] for r in g))
            for k in ['q_peak','x_peak','x1','x2','x3','q_rms','x_rms']:
                vals=np.array([r[k+'_diff'] for r in g])
                wins,losses=int(sum(vals<0)),int(sum(vals>0))
                out.update({k+'_wins':wins,k+'_losses':losses,k+'_ties':12-wins-losses,k+'_p':sign_p(wins,losses),
                            k+'_med_diff':np.median(vals),k+'_med_ratio':med(g,k+'_ratio')})
            stat.append(out)
    table('contrasts.csv',contrasts)
    table('wins.csv',stat)
    joint=[]
    for i in range(12):
        cases=[by[i,c,'adaptive'] for c in FAULTS]
        r=dict(object=i,q_pass_all=int(all(v['q_pass'] for v in cases)),q_max=max(v['q_peak'] for v in cases),
               x_max=max(v['x_peak'] for v in cases),joint_vs_both=int(all(both(i,c,m) for c in FAULTS for m in ['thermal','GLS'])),
               ports_vs_both=int(all(all_ports(i,c,m) for c in FAULTS for m in ['thermal','GLS'])))
        for m in methods:
            if m=='adaptive':continue
            r['joint_'+m]=int(all(both(i,c,m) for c in FAULTS))
            for k in ['q_peak','x_peak','x1','x2','x3']:
                r[k+'_wins_'+m]=int(all(by[i,c,'adaptive'][k]<by[i,c,m][k] for c in FAULTS))
        joint.append(r)
    table('all_faults.csv',joint)

def run():
    seal=json.loads((WORK/'closed.json').read_text())
    assert seal['closed']==1080
    labels=json.loads((WORK/'vault'/'labels.json').read_text())
    assert len(labels)==120 and len({r['id']for r in labels})==120
    table('views.csv',labels)
    rows=[];diagnosis=[];faults=[];candidates=[]
    labels_k=[];scores_k=[]
    for label in labels:
        i=label['object']; key=label['id']
        p=WORK/'pred'/(key+'.npz')
        with np.load(WORK/'vault'/f'{i}.npz',allow_pickle=False) as src:
            vault=dict(src)
        with np.load(p,allow_pickle=False) as src:
            pred=dict(src)
        metadata=json.loads(p.with_suffix('.json').read_text())
        for m in seal['methods']:
            row=measure(pred,label,m,vault)
            if m in metadata:
                meta=metadata[m]
                row.update(vf_order=meta['order'],extended=int(meta['extended']),vf_pass=int(meta['passed']),
                           vf_sse=meta['sse'],vf_n=meta['nreal'])
                if m+'_vf_q' in pred:
                    row['pre_fallback_q_peak']=max(100*norm(pred[m+'_vf_q']-vault['q'])/norm(vault['q']-vault['bg']))
                for h in meta['history']:
                    record=dict(id=key,method=m,**h)
                    record['wall'],record['cpu']=record.pop('seconds')
                    candidates.append(record)
            rows.append(row)
        shift=int(pred['shift'])
        phase=np.roll(pred['jump'],-shift)
        scores=np.roll(pred['score'],-shift)
        target=np.zeros(141,bool);target[label['jumps']]=True
        deg=np.zeros(141);deg[label['jumps']]=label['degrees']
        est=np.rad2deg(np.roll(pred['phase'],-shift))
        truth=group(label['shift'],target.any())
        result=group(shift,phase.any()) if not pred['drop'].any() else 'other'
        score=float(max(pred['shift_score'],pred['score'].max(),
                         (pred['e0'][pred['drop']]/pred['thresholds'][0]).max(initial=0.)))
        rec=dict(id=key,object=i,condition=label['condition'],truth=truth,prediction=result,true_shift=label['shift'],
                 shift=shift,shift_score=float(pred['shift_score']),fault_score=score,phase_score=scores.max(),
                 TP=int((phase&target).sum()),FP=int((phase&~target).sum()),FN=int((~phase&target).sum()),TN=int((~phase&~target).sum()),
                 drop=int(pred['drop'].sum()),chart_fail=int(pred['failed_chart'].sum()),max_b=float(pred['max_b']),
                 detection_wall=pred['detector_s'][0],detection_cpu=pred['detector_s'][1],all_wall=pred['all_seconds'][0],
                 all_cpu=pred['all_seconds'][1])
        diagnosis.append(rec)
        labels_k.append(target);scores_k.append(scores)
        for j in np.flatnonzero(phase|target):
            faults.append(dict(id=key,object=i,condition=label['condition'],index=j,ghz=F[j],target=deg[j],pred_deg=est[j],
                               abs_err=abs(est[j]-deg[j]),evidence=scores[j]))
    assert len(rows)==1080
    table('paired.csv',rows);table('detection.csv',diagnosis);table('phase.csv',faults)
    table('vf_candidates.csv',candidates)
    count=Counter((r['truth'],r['prediction']) for r in diagnosis)
    table('confusion.csv',[dict(truth=t,**{p:count[t,p] for p in TRUTH_NAMES+['other']}) for t in TRUTH_NAMES])
    tasks=[('any', [r['truth']!='clean' for r in diagnosis], [r['fault_score'] for r in diagnosis]),
           ('shift',[bool(r['true_shift']) for r in diagnosis],[r['shift_score'] for r in diagnosis]),
           ('phase',[r['truth'] in ('phase','mixed') for r in diagnosis],[r['phase_score'] for r in diagnosis]),
           ('phase_bin',labels_k,scores_k)]
    rr,cc=zip(*(roc(*args) for args in tasks))
    table('roc_summary.csv',list(rr));table('roc.csv',sum(cc,[]))
    aggregate(rows,seal['methods'])
    runtime=[]
    for method in seal['methods']:
        for cond in ['clean','fault','all']:
            group_rows=[r for r in rows if r['method']==method and
                        (cond=='all' or (cond=='fault')==(r['condition'] in FAULTS))]
            row=dict(method=method,scope=cond,n_sweeps=len(group_rows))
            for k in ['ab_wall','ab_cpu','fit_wall','fit_cpu','predict_wall','predict_cpu','wall_s','cpu_s']:
                vals=[r[k] for r in group_rows]
                row.update({k+'_sum':sum(vals),k+'_median':float(np.median(vals)),k+'_max':max(vals)})
            for k in ['n_cap','n_tol','n_reject','selected_wrong','enumerated_multi','extended','vf_pass']:
                row[k]=sum(r.get(k,0) for r in group_rows)
            runtime.append(row)
    table('runtime.csv',runtime)
    # Account for each shared calibration once in the end-to-end ledger.
    fronts={r['id']:r['front'] for r in labels}
    unique={fronts[r['id']]:r for r in rows}
    assert len(unique)==48
    total=dict(front_unique=len(unique),sweeps=len(labels),methods=len(seal['methods']))
    for kind in ('cpu','wall'):
        total['front_'+kind]=sum(r['ab_'+kind] for r in unique.values())
        total['backend_'+kind]=sum(r['all_'+kind] for r in diagnosis)
        total['sum_'+kind]=total['front_'+kind]+total['backend_'+kind]
        total['median_detector_'+kind]=med(diagnosis,'detection_'+kind)
    table('compute.csv',[total])
    print('Scored',len(rows),'anonymous estimators on',len(labels),'paired sweeps.')
if __name__=='__main__':run()
