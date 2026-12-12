"""Physical-score summaries with a common 12-grid material projection and native-grid diagnostics."""
from pathlib import Path
import numpy as np,csv,json
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'synthetic'
ART=HERE.parents[2]/'.artifacts'/HERE.parent.name/'synthetic2'
M=('Geom-LM','Mesh-LM','Mesh-Soft','Mesh-Port')
OLD=('DBIM-LM','Fisher-VNA','FFT-CIE-I','Soft-Wave','Port-Wave','Shape-LM','Shape-Soft','Shape-Port')
FORMAL=HERE/'formal'
K=('rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative')
NATIVE=('native_rel_l2','native_iou_30',*K[2:])
EXACT=('native_fine_rel_l2','native_iou_30',*K[2:])
REPORT=K+('target_interior_rel_l2','background_rms','train_delta','train_sigma','paid_s','prediction_s',
        'native_rel_l2','native_fine_rel_l2','native_iou_30','native_target_interior_rel_l2','native_background_rms',
        'native_volume_ratio','h1_relative','h2_relative','h1_sigma','h2_sigma')
ALL=tuple(f'{k}_e{i:02d}' for k in ('shell','hollow','gap') for i in (6,9,12))
DEV=('shell_e09','hollow_e09')
OTHER=tuple(x for x in ALL if x not in DEV)
SETS={'all':ALL,'dev':DEV,'other':OTHER}
for b in ('shell','hollow','gap'):SETS[b]=tuple(x for x in ALL if x.startswith(b))
for e in (6,9,12):SETS[str(e)]=tuple(x for x in ALL if x.endswith(str(e)))
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
def retrieve(g=24,budget='wall180'):
    current=[r for r in read(FORMAL/f'scores{g}.csv') if r['budget']==budget]
    assert len(current)==len(ALL)*len(M),(g,budget,len(current))
    scores={(r['target'],r['method']):r for r in current}
    for r in read(PREV/'formal'/f'scores{g}.csv'):
        if r['budget']!=budget:continue
        r['paid_s']=r['wall_seconds']
        r['prediction_s']=r['prediction_seconds']
        r['n']='12'
        extra={'native_'+k:v for k,v in r.items() if 'native_'+k in REPORT}
        r.update(extra)
        scores[r['target'],r['method']]=r
    assert len(scores)==len(ALL)*(len(OLD)+len(M))
    return scores
def comparison(a,b,keys=K):
    diffs=np.array([float(a[k])-float(b[k]) for k in keys])
    wins=(diffs*np.array([1.,-1.,1.,1.])<0).astype(int)
    return {**dict(zip(('d_material','d_iou','d_h1','d_h2'),diffs)),
            **dict(zip(('win_material','win_iou','win_h1','win_h2'),wins)),
            'four':int(wins.all()),'three':int(wins[[0,2,3]].all())}
def table():
    rows=[];pairs=[];stats=[]
    contrasts=[(M[1],M[0]),(M[2],M[1]),(M[3],M[2]),(M[3],M[1]),(M[3],M[0]),(M[2],M[0])]
    contrasts.extend((a,b) for a in M for b in OLD)
    for budget in ('wall180','full'):
        for g in (24,32):
            scores=retrieve(g,budget)
            for group,cases in SETS.items():
                tag=dict(budget=budget,grid=g,subset=group,n_cases=len(cases))
                for method in (*OLD,*M):
                    values=[scores[c,method] for c in cases]
                    row=dict(**tag,method=method)
                    row.update({k:np.median([float(v[k]) for v in values]) for k in REPORT})
                    rows.append(row)
                for key,fields in (('common',K),('native',NATIVE),('integrated',EXACT)):
                    for a,b in contrasts:
                        info=dict(grid=g,budget=budget,material_scale=key,method=a,baseline=b)
                        results=[comparison(scores[c,a],scores[c,b],fields) for c in cases]
                        if group=='all':
                            pairs.extend(dict(**info,target=c,**r) for c,r in zip(cases,results))
                        if group in ('all','other','dev'):
                            stats.append(dict(**info,subset=group,n_cases=len(cases),
                                 **{k:np.median([r[k] for r in results]) if k.startswith('d_') else sum(r[k] for r in results)
                                   for k in results[0]}))
    write(HERE/'medians.csv',rows)
    write(HERE/'paired_conditions.csv',pairs)
    write(HERE/'wins.csv',stats)
def costs():
    records=read(FORMAL/'scores24.csv')
    branches=read(FORMAL/'stages.csv')
    timeline=read(FORMAL/'history.csv')
    rows=[]
    for r in records:
        if r['budget']!='full':continue
        c,m=r['target'],r['method']
        s=[q for q in branches if q['target']==c and q['method']==m]
        trials=[q for q in timeline if q['target']==c and q['method']==m]
        fine=[q for q in trials if q['n']==r['n'] and q['nf']=='4']
        active=[q for q in trials if q['stage']=='polish' and q['accepted']=='True']
        drop=1-float(active[-1]['train'])/float(active[-6]['train']) if len(active)>5 else None
        rows.append(dict(target=c,ident=r['ident'],method=m,cpu_s=r['cpu_s'],
                  shared_s=r['shared_s'],arm_s=r['arm_s'],paid_s=r['paid_s'],prediction_s=r['prediction_s'],
                  rank_time=min(float(q['seconds']) for q in fine),selected_s=r['chosen_s'],
                  stop=r['stop'],finest_trials=len(fine),fine_accepted=sum(q['accepted']=='True' for q in fine),
                  dropped5=drop,calibration_solve_count=sum(int(q['aux_count']) for q in s),
                  final_steps=s[-1]['iterations'],final_accepted=s[-1]['accepted'],
                  max_residual=max(float(q['max_residual']) for q in trials),end_loss=active[-1]['train'],
                  selected_loss=r['train_delta'],rechecked_at_180=sum(float(q['seconds'])<=180 for q in fine)))
    write(HERE/'costs.csv',rows)
if __name__=='__main__':
    table()
    costs()
