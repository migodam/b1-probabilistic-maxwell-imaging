"""Descriptive two-by-two contrast. Use archived outcomes only, never change the gate."""
from assess import RESULTS,read,csvout
from collections import defaultdict
from statistics import mean
MET=('rel_l2','iou_30','h1_sigma','h2_sigma')
def decompose():
    allrows=defaultdict(dict)
    for name in ('faults','refine_C'):
        for r in read(RESULTS/(name+'.csv')):
            if r['mode']=='parent' and int(r['k']) and r['arm'] in ('mid','adapt'):
                allrows[r['target'],int(r['k'])][r['method'],r['arm']]=r
    assert len(allrows)==24
    detail=[]
    for (t,k),g in sorted(allrows.items()):
        b,a,c,d=[g[z] for z in (('base','mid'),('auto','mid'),('base','adapt'),('auto','adapt'))]
        pattern=str(c['trigger'])+str(d['trigger'])
        for key in MET:
            s=-1 if key=='iou_30' else 1
            old,new,base,auto=(s*float(q[key]) for q in (b,a,c,d))
            # Positive entries reduce the loss. The arm switch includes changes in both
            # discretization and allowed work. Do not interpret a subset as randomized.
            fix=old-new; raw=old-base; corrected=new-auto; net=base-auto
            interaction=corrected-raw
            assert abs(net-(fix+interaction))<1e-10
            if pattern[0]=='0': assert raw==0
            if pattern[1]=='0': assert corrected==0
            detail.append(dict(target=t,k=k,trigger_pattern='T'+pattern,quantity=key,
                  mid_gain=fix,base_refine_gain=raw,auto_refine_gain=corrected,
                  interaction=interaction,adaptive_gain=net,flip=int(fix*net<0)))
    rows=[]
    for pat in ['all']+sorted({r['trigger_pattern'] for r in detail}):
        for key in MET:
            z=[q for q in detail if q['quantity']==key and (pat=='all' or q['trigger_pattern']==pat)]
            row=dict(pattern=pat,quantity=key,conditions=len(z),objects=len({q['target'] for q in z}),
                     flips=sum(q['flip'] for q in z))
            for m in ('mid_gain','base_refine_gain','auto_refine_gain','interaction','adaptive_gain'):
                row[m]=mean(q[m] for q in z)
                row[m+'_wtl']='/'.join(str(sum((q[m]>0)-(q[m]<0)==v for q in z)) for v in (1,0,-1))
            rows.append(row)
            print(pat,key,len(z),row['mid_gain_wtl'],row['adaptive_gain_wtl'],row['flips'],
                  *(round(row[m],5) for m in ('mid_gain','base_refine_gain','auto_refine_gain','interaction','adaptive_gain')))
    csvout('interaction',detail);csvout('interaction_means',rows)
if __name__=='__main__':decompose()
