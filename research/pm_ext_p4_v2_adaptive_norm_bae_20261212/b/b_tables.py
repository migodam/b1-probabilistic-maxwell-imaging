"""Derived paired evidence and cost tables. No choices are returned to the solver."""
import csv,os,json,math
from pathlib import Path
import numpy as np
from b_replay import arrays,table,BASE,HERE,PRIMARY,ARMS,METRICS

TMP=Path(os.getenv('B2_CROSS_DIR',BASE if BASE!=HERE else HERE.parents[2]/'.artifacts'/HERE.parent.name/'b'))
def write(name,records):
    with (BASE/name).open('w',encoding='utf8',newline='') as f:
        fields=list(dict.fromkeys(k for q in records for k in q))
        w=csv.DictWriter(f,fields,lineterminator='\n')
        w.writeheader()
        w.writerows(records)

def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20))
def signed(x):
    w=int(np.sum(x<0));n=int(np.sum(x!=0))
    return min(1.,2*sum(math.comb(n,j) for j in range(min(w,n-w)+1))/2**n)

def main():
    rows=[q for q in table('b_objects.csv') if q['budget']=='work45']
    assert len(rows)==252
    vals=arrays()
    index={k:j for j,k in enumerate(vals['key'])}
    per=[];risk=[];summary=[];timing=[]
    def single(f,scene,method,i):
        r=next(r for r in rows if int(r['nfreq'])==f and r['scene']==scene and r['arm']==method and int(r['i'])==i)
        return r
    for F in (1,3):
        for scene in ('legacy','shared','exact'):
            ref=[single(F,scene,'v8',i) for i in range(6)]
            primary=[single(F,scene,'adaptive',i) for i in range(6)]
            for i,(base,q) in enumerate(zip(ref,primary)):
                out=dict(scene=scene,nfreq=F,object_id=q['object_id'],token=q['token'],route=q['branch'])
                for k in (*METRICS,'phase_rms_deg','inside_rel_l2','bg_rms','volume_ratio'):
                    out['v8_'+k]=float(base[k]);out['adaptive_'+k]=float(q[k])
                out['wins']=sum(out['adaptive_'+k]<out['v8_'+k] for k in PRIMARY)
                out['all3']=out['wins']==3
                per.append(out)
            for method in ARMS:
                group=[single(F,scene,method,i) for i in range(6)]
                cur=dict(scene=scene,nfreq=F,arm=method,identical_x=sum(
                    np.array_equal(vals['x'][index[q['key']]],vals['x'][index[b['key']]]) for b,q in zip(ref,group)))
                for col in METRICS:
                    b=np.array([float(r[col]) for r in ref])
                    q=np.array([float(r[col]) for r in group])
                    cur[col+'_risk_ratio']=np.sum(q*q)/np.sum(b*b)
                    cur[col+'_efficiency']=1./cur[col+'_risk_ratio']
                risk.append(cur)
                if method!='adaptive':
                    same_all=np.ones(6,bool)
                    ab=dict(scene=scene,nfreq=F,comparison='adaptive minus '+method)
                    for col in METRICS:
                        delta=np.array([float(q[col])-float(r[col]) for q,r in zip(primary,group)])
                        ab[col+'_median_delta']=np.median(delta)
                        ab[col+'_wins']=int(sum(delta<0))
                        ab[col+'_ties']=int(sum(delta==0))
                        ab[col+'_two_sided_sign']=signed(delta)
                        if col in PRIMARY:same_all&=delta<0
                    ab['all3']=int(same_all.sum())
                    summary.append(ab)
        for method in ARMS:
            group=[q for q in rows if int(q['nfreq'])==F and q['arm']==method]
            timing.append(dict(nfreq=F,arm=method,n=len(group),
                fev_cap=sum(int(q['nfev'])==45 for q in group),
                converged=sum(q['success']=='True' for q in group),
                over_cutoff=sum(q['limit_exceeded']=='True' for q in group),
                median_fev=np.median([int(q['nfev']) for q in group]),
                median_s=np.median([float(q['seconds']) for q in group]),
                median_cpu=np.median([float(q['cpu']) for q in group]),
                p95_s=np.percentile([float(q['seconds']) for q in group],95),
                max_s=max(float(q['seconds']) for q in group),
                total_cpu_with_repeated_preprocess=sum(float(q['cpu']) for q in group),
                total_s_with_repeated_preprocess=sum(float(q['seconds']) for q in group)))
    write('b_paired.csv',per)
    write('b_risk.csv',risk)
    write('b_contrasts.csv',summary)
    write('b_time.csv',timing)
    cross=[]
    for folder,case in [('xinan_complete','paired'),('interrupted','interrupted')]:
        for f in sorted((TMP/folder).glob('*.npz')):
            with np.load(f,allow_pickle=False) as z:
                log=json.loads(z['receipt'].item())
                key=f"{log['token']}:{log['nfreq']}:{log['arm']}:0"
                row=next(q for q in rows if q['key']==key)
                j=index[key];i=int(row['i'])
                F=int(row['nfreq'])
                x=z['x'].reshape(6,6,6)
                tr=vals['truth'][i]
                cross.append(dict(group=case,key=key,arm=row['arm'],nfreq=F,scene=row['scene'],object_id=row['object_id'],
                    cloud_nfev=int(row['nfev']),xinan_nfev=log['nfev'],cloud_cpu=float(row['cpu']),xinan_cpu=log['cpu'],
                    cloud_s=float(row['seconds']),xinan_s=log['seconds'],xinan_stop=log['stop'],cloud_stop=row['stop'],
                    x_rel=rel(x,vals['x'][j]),S_rel=rel(z['S'],vals['S'][j,:F]),
                    pred_rel=rel(z['prediction'],vals['prediction'][j,:F]),gamma_rel=rel(z['gamma'],vals['gamma'][j,:F]),
                    xinan_rel_l2=rel(x,tr),cloud_rel_l2=rel(vals['x'][j],tr)))
    if cross:write('b_cross_device.csv',cross)
    print('Derived paired, risk, contrast and cost tables. Archived device checks',len(cross))

if __name__=='__main__':main()
