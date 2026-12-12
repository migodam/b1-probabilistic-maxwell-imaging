"""Hold out whole objects in sensitivity summaries. No model refits or variant selection."""
from seal_predictions import *
sys.path.insert(0,str(here5))
from offline import getcsv
from collections import defaultdict
from gallery import GROUPS
labels={'old':'原组','new':'首次确认','offset':'跨块复演','shift':'新确认'}
def val(rows,k):return float(np.mean([float(a[k]) for a in rows]))
def metrics():
    pairs=getcsv(E4/'paired.csv')
    stats=[];per_item=[];folds=[]
    for g in labels:
        for arm in sorted(set(r['baseline'] for r in pairs if r['group']==g)):
            sent=[]
            for n,_ in GROUPS[g]:
                q=[r for r in pairs if r['group']==g and r['baseline']==arm and r['target']==n]
                assert len(q)==2 and {r['snr'] for r in q}=={'70','80'}
                rec=dict(group=g,target=n,baseline=arm)
                for k in ('rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma worse_wave charged_s'.split()):
                    rec[k]=val(q,k)
                    rec[k+'_both']=int(all(float(r[k])*(1 if 'iou' not in k else -1)<0 for r in q))
                for k in ('both_waves','wins4','native_both','native_all'):
                    rec[k+'_both']=int(all(int(r[k]) for r in q))
                sent.append(rec)
            per_item+=sent
            for k in 'rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma worse_wave charged_s'.split():
                z=[]
                for drop in sent:
                    subset=[v for v in sent if v!=drop]
                    assert len(subset)==5
                    item=dict(group=g,baseline=arm,field=k,excluded=drop['target'],mean=val(subset,k))
                    z.append(item['mean']);folds.append(item)
                plus=(1 if 'iou' not in k else -1)
                stats.append(dict(group=g,baseline=arm,field=k,mean=val(sent,k),omit_one_min=min(z),omit_one_max=max(z),
                    better_all_folds=int(all(u*plus<0 for u in z)),objects_better=sum(v[k]*plus<0 for v in sent),
                    objects_better_twice=sum(v[k+'_both'] for v in sent)))
    write_csv(E4/'effects.csv',stats)
    write_csv(E4/'paired_material.csv',per_item)
    write_csv(E4/'omit_one.csv',folds)
def modes():
    alloc=getcsv(E4/'modes.csv')
    present=[]
    for g in labels:
        for db in ('70','80'):
            for tag in ('U','I','L','G'):
                part=[r for r in alloc if (r['group'],r['snr'],r['arm'],r['stage'])==(g,db,'A',tag)]
                assert len(part)==6
                q=dict(group=g,snr=db,stage=tag,n=6)
                for k in ('total','block','overlap','alternating'):
                    for stat in ('reduction','shift','fraction'):
                        u=stat+'_'+k
                        q[u]=val(part,u)
                    q[k+'_improved']=sum(float(r['reduction_'+k])>0 for r in part)
                q['leakage']=max(float(r['error_leakage']) for r in part)
                assert abs(q['reduction_total']-sum(q['reduction_'+k] for k in ['block','overlap','alternating']))<1.e-10
                present.append(q)
    write_csv(E4/'energy.csv',present)
def frontier():
    rows=getcsv(E4/'scores.csv')
    past=[r for r in getcsv(E/'scores.csv') if r['arm'] in ('PM','Fisher') and r['stage']=='full']
    parent=getcsv(E4/'parent_scores.csv')
    assert len(parent)==24
    for r in parent:
        r.update(group='old',hardware='NVIDIA L4',fine4=int(float(r['native_l2'])<=.3 and float(r['native_iou'])>=.7 and int(r['waves'])))
    rows+=parent
    for r in past:r.update(group='old',hardware='CPU',fine4=int(float(r['native_l2'])<=.3 and float(r['native_iou'])>=.7 and int(r['waves'])))
    points=[];names={}
    for g in ('shift','old','new','offset'):
        names[g]=labels[g]+' · 六件中位'
    for g in names.copy():
        for n,nm in GROUPS[g]:names[n]=labels[g]+' · '+nm
        for n in [g]+[t for t,_ in GROUPS[g]]:
            for db in ('70','80'):
                q=[r for r in rows+past if r['group']==g and r['snr']==db and (n==g or r['target']==n)]
                for a,k in sorted({(r['arm'],r['stage']) for r in q}):
                    part=[r for r in q if r['arm']==a and r['stage']==k]
                    assert len(part)==(6 if n==g else 1)
                    d={key:float(np.median([float(v[key]) for v in part]))
                        for key in 'charged_s rel_l2 native_l2 iou_30 native_iou h1_sigma h2_sigma'.split()}
                    pts=dict(n=n,s=int(db),t=k,a=k if k in ('I','L','G') else a,N=len(part),
                         count=sum(int(r['joint4']) for r in part),count_fine=sum(int(r['fine4']) for r in part),
                         hw='/'.join(sorted(set(r['hardware'] for r in part))),**d)
                    points.append(pts)
    write_csv(E4/'frontier.csv',points)
    enc=lambda v:json.dumps(v,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    (here5/'frontier.html').write_text((here5/'frontier.template.html').read_text().replace('__POINTS__',enc(points)).replace('__NAMES__',enc(names)))
    print('paired cases',len(names),'objects 24, Pareto entries',len(points))
if __name__=='__main__':
    verify()
    metrics();modes();frontier()
