"""Pre-registered conjunctions, exact paired sign tests and actual delete-one summaries."""
from study import *
from io_utils import save,read
from itertools import product
from collections import defaultdict
FIELDS=('rel_l2','h1_noisy_contrast_relative','h2_noisy_contrast_relative')
OTHER=('fine_rel_l2','h1_clean_contrast_relative','h2_clean_contrast_relative',
       'inside_rel_l2_30','bg_rms_30','h1_noisy_rms','h2_noisy_rms','rel_l2_at_16','rel_l2_at_40')
ADD=('iou_30','fpr','fdp','tpr','core_ratio','volume_ratio','peak_error','centroid_error',
     'all_detected','missed','unassigned_peaks','core_relative_l2')
def sign_p(x):
    x=np.asarray(x)
    signs=np.array(list(product((-1.,1.),repeat=len(x))))
    return float(np.mean(signs@x<=np.sum(x)+1e-12))
def pairwise(k,full=False):
    arms1=('serial','pipe','serial_native')
    for b in arms1:
        for ref in ('empty','network','random')+(('archive','wire','uniform') if k==24 else ()):
            yield b,ref,k
        if k!=24:
            for ref in ('empty','network','archive','wire'):yield b,ref,24
    if k!=24:
        for b in ('empty','network','random'):yield b,'empty',24
    for b,r in [('serial_native','serial'),('pipe','serial'),('network','empty'),('random','empty')]:
        yield b,r,k
    if k==24:
        for b,r in [('biased','serial'),('hard','sharp'),('biased','hard'),('serial','sharp'),
                    ('biased','empty'),('sharp','empty'),('hard','empty'),('wire','archive'),
                    ('archive','empty'),('wire','empty'),('network','archive'),('uniform','empty'),('uniform','network')]:
            yield b,r,k

def paired_ratio(x,y):
    if y==0:return 1. if x==0 else np.inf
    return x/y

def delta(u,v):
    ratios=[paired_ratio(u[f],v[f]) for f in FIELDS]
    iou=u['iou_30']-v['iou_30']
    valid=u['converged'] and v['converged']
    result=dict(complete=valid,notable=max(ratios)>1.10 or iou<-.05,severe=max(ratios)>1.50)
    for perc in (0,5,10):
        ok=max(ratios)<=1.+perc/100 and iou>=(-.02 if perc else 0.)
        result[f'pass{perc}']=bool(ok and valid)
        result[f'raw{perc}']=bool(ok)
    for f in FIELDS+OTHER:
        if f in u and f in v and v[f]!='' and u[f]!='':
            result[f+'_ratio']=paired_ratio(u[f],v[f])
    for f in ADD:
        if f in u and f in v and v[f]!='' and u[f]!='':result[f+'_delta']=u[f]-v[f]
    return result

def aggregate(d):
    good=all(r['complete'] for r in d)
    out=dict(complete=bool(good))
    for k in ('pass0','pass5','pass10','raw0','raw5','raw10'):
        out[k]=all(r[k] for r in d)
    for k in ('notable','severe'):out[k]=any(r[k] for r in d)
    for f in d[0]:
        if f.endswith('_ratio'):out[f]=np.exp(np.mean(np.log([r[f] for r in d])))
        if f.endswith('_delta'):out[f]=np.mean([r[f] for r in d])
    return out

def compare(table,names,tag,k,b,ref,rk,flat,objects,loo):
    base=dict(panel=tag,arm=b,k=k,ref_arm=ref,ref_k=rk)
    arr=[]
    for n in names:
        d=[]
        for s in SNRS:
            u=table[n,s,k,b]
            v=table[n,s,rk,ref]
            diff=delta(u,v)
            d.append(diff)
            flat.append(dict(**base,target=n,snr=s,**diff))
        z=aggregate(d);arr.append(z)
        objects.append(dict(**base,target=n,**z))
    result=dict(**base,n=len(names))
    for f in ('pass0','pass5','pass10','raw0','raw5','raw10','notable','severe'):
        result[f]=int(sum(x[f] for x in arr))
    result['ineligible']=sum(not r['complete'] for r in arr)
    for f in arr[0]:
        if f.endswith('_ratio'):
            q=np.log([r[f] for r in arr])
            result[f]=np.exp(q.mean())
            if f=='rel_l2_ratio':
                result.update(wins=int(sum(q<0)),p_lower=sign_p(q))
        if f.endswith('_delta'):result[f]=np.mean([r[f] for r in arr])
    result['win_joint']=bool(result['p_lower']<=.05 and all(result[f+'_ratio']<=1 for f in FIELDS) and
       result['iou_30_delta']>=0. and result['ineligible']==0)
    trials=[]
    for j,n in enumerate(names):
        rem=arr[:j]+arr[j+1:]
        q=aggregate(rem)
        lp=np.log([r['rel_l2_ratio'] for r in rem])
        subset=dict(**base,omitted=n,n_train=0,n_test=len(rem),p_lower=sign_p(lp),
           n_pass=sum(r['pass5'] for r in rem),**{f:v for f,v in q.items() if f.endswith(('_ratio','_delta'))})
        loo.append(subset)
        trials.append(q['rel_l2_ratio'])
    result.update(loo_min=min(trials),loo_max=max(trials))
    return result

def summarize(rows):
    table={(r['target'],int(r['snr']),int(r['k']),r['arm']):r for r in rows}
    assert len(table)==len(rows)==816
    previous=read(EV/'historical.csv')
    for r in previous:
        r['converged']=False  # historical solver used different stopping rules, no new certificate
        table[r['target'],int(r['snr']),24,r['arm']]=r
    comparisons=[];individual=[];objects=[];loo=[];history=[]
    for tag,names in [('classic',TARGETS),('sparse',SPARSE)]:
        for k in KS:
            for b,ref,rk in pairwise(k):
                comparisons.append(compare(table,list(names),tag,k,b,ref,rk,individual,objects,loo))
    for b in ('serial','serial_native','pipe','empty','archive','wire'):
        for ref in ('pm_one_stage','vvna_passive_cov','vvna_free_unweighted'):
            h=compare(table,list(TARGETS),'classic',24,b,ref,24,[],[],[])
            history.append({k:v for k,v in h.items() if not k.startswith('pass') and k not in ('win_joint','ineligible')})
    loc={(r['target'],r['snr'],r['arm']):r for r in read(EV/'localizer.csv') if r['round']==1 and r['k']==24}
    offset=[]
    for t in SPARSE:
        for snr in SNRS:
            for b,ref in [('biased','serial'),('hard','sharp')]:
                p,q=loc[t,snr,b],loc[t,snr,ref]
                diff=delta(table[t,snr,24,b],table[t,snr,24,ref])
                off=p['peak_error']-q['peak_error']
                offset.append(dict(target=t,snr=snr,arm=b,ref_arm=ref,
                     orig_error=q['peak_error'],biased_error=p['peak_error'],offset=off,
                     displaced=off>=.125,**diff))
    for name,item in [('paired',comparisons),('individual',individual),('objects',objects),('delete_one',loo),
                      ('historical_pairs',history),('mislocalization',offset)]:save(EV/(name+'.csv'),item)
    groups=defaultdict(list)
    for r in rows:groups[r['panel'],r['arm'],r['k'],r['snr']].append(r)
    medians=[]
    for (tag,b,k,s),arr in groups.items():
        assert len(arr)==6
        row=dict(panel=tag,arm=b,k=k,snr=s,n=6,converged=sum(x['converged'] for x in arr))
        for f in FIELDS+OTHER+ADD+('fit_s','cpu_s','predict_s','four_trials','mvp','train_rms_sigma','kkt','model_drop_bound'):
            if f in arr[0] and arr[0][f]!='':row[f]=np.median([r[f] for r in arr])
        medians.append(row)
    save(EV/'medians.csv',medians)
    print('Comparisons, individual, leave-one-out, history',len(comparisons),len(individual),len(loo),len(history))
if __name__=='__main__':summarize(read(EV/'scores.csv'))
