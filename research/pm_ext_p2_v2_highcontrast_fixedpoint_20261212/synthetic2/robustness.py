"""Descriptive intersections. Never used for candidate selection or tuning."""
from compare import *
from collections import Counter

def statistics():
    baselines={'three':OLD[:3],'eight':OLD,'same_shape':OLD[-3:]}
    rows=[]
    for budget in ('wall180','full'):
        scores={g:retrieve(g,budget) for g in (24,32)}
        for name,keys in (('common',K),('integrated',EXACT)):
            for group,prior in baselines.items():
                for arm in M:
                    for target in ALL:
                        item=dict(target=target,method=arm,development=int(target in DEV),budget=budget,
                                  scale=name,baselines=group)
                        both=True
                        for g,lookup in scores.items():
                            cand=lookup[target,arm]
                            failed=[b for b in prior if not comparison(cand,lookup[target,b],keys)['four']]
                            item['nonwins_'+str(g)]='|'.join(failed)
                            item['all_'+str(g)]=int(not failed)
                            both=both and not failed
                        item['both']=int(both)
                        rows.append(item)
    write(HERE/'win_intersections.csv',rows)
    agg=[]
    for group,cases in SETS.items():
        if group not in ('all','other','shell','gap','hollow'):continue
        counts={}
        for x in rows:
            if x['target'] not in cases:continue
            tuple_id=x['budget'],x['scale'],x['baselines'],x['method']
            total=counts.setdefault(tuple_id,Counter())
            for key in ('all_24','all_32','both'):total[key]+=x[key]
        for (budget,scale,baselines,method),vals in counts.items():
            agg.append(dict(group=group,n=len(cases),budget=budget,scale=scale,baselines=baselines,method=method,**vals))
    write(HERE/'win_summary.csv',agg)
    for r in agg:
        if r['budget']=='wall180' and r['group']=='all' and r['scale']=='common' and r['baselines'] in ('three','eight'):print(r)

if __name__=='__main__':statistics()
