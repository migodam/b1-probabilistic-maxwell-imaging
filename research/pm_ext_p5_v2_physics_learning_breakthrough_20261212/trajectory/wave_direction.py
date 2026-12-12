"""After all seals. Exact decomposition of a fixed *wave* difference, no feedback to solvers."""
import numpy as np
from evaluate import verify, records, select, unique, E7, U, truthfile, estimates, timer, write_csv, mean, csv
from gallery import GROUPS
from repeat import vector

def difference(source,ref,truth):
    direction=source-ref
    aim=truth-ref
    dim=2*ref.size
    norm=lambda x:float(np.vdot(x,x).real/dim)
    energy=norm(direction)
    along=float(np.vdot(direction,aim).real/dim)
    gain=2*along-energy
    assert np.isclose(norm(aim)-norm(aim-direction),gain,atol=1e-8,rtol=1e-9)
    return dict(norm2=energy,dot=along,ref_mse=norm(aim),gain=gain)

def label(dot,energy):
    if energy==0:return 'equal'
    if dot<=0:return 'away'
    if 2*dot<=energy:return 'overshoot'
    return 'improve'

def run():
    verify()
    pace=timer()
    table=records('scores')
    results=[];cells=[];summary=[]
    effects=records('by_material')
    jack=[]
    for g,items in GROUPS.items():
        for name,_ in items:
            with np.load(truthfile(g,name)) as gt:
                samples={(arm,s):estimates(g,name,s,arm)[2:] for s in [70,80] for arm in ['A','X','V','C']}
                for ref in ['X','V','C']:
                    for j,k in enumerate(['h1','h2']):
                        row=dict(group=g,target=name,ref=ref,band=k)
                        batch=[]
                        for db in [70,80]:
                            sigma=float(gt[k+'_sigma_'+str(db)])
                            proj=lambda w:vector(k,w)/sigma
                            a=proj(samples['A',db][j])
                            b=proj(samples[ref,db][j])
                            data=difference(a,b,proj(gt[k+'_'+str(db)]))
                            clean=difference(a,b,proj(gt[k+'_clean']))
                            data.update(clean_gain=clean['gain'],clean_dot=clean['dot'])
                            x,y=[float(unique(table,group=g,target=name,snr=db,arm=key)[k+'_sigma']) for key in [ref,'A']]
                            assert np.isclose(x*x-y*y,data['gain'],atol=1.e-7,rtol=1.e-8)
                            batch.append(data)
                            results.append(dict(**row,snr=db,**data,outcome=label(data['dot'],data['norm2'])))
                        avg={q:mean(batch,q) for q in batch[0]}
                        cells.append(dict(**row,**avg,outcome=label(avg['dot'],avg['norm2']),
                                      clean_outcome=label(avg['clean_dot'],avg['norm2'])))
                pace()
        for ref in ['X','V','C']:
            sub=select(effects,group=g,ref=ref)
            assert len(sub)==6
            for name,_ in items:
                z=[q for q in sub if q['target']!=name]
                a={k:mean(z,'diff_'+k) for k in ['native_l2','native_iou','h1_sigma','h2_sigma']}
                diff=sum(int(q['both_db'])-int(q['ref_both_db']) for q in z)
                ok=all(a[k]<0 for k in a if k!='native_iou') and a['native_iou']>0 and diff>=0
                jack.append(dict(group=g,ref=ref,omit=name,n=len(z),**a,delta_both_db=diff,net=int(ok)))
            for k in ['h1','h2']:
                z=select(cells,group=g,ref=ref,band=k)
                assert len(z)==6
                q=dict(group=g,ref=ref,band=k,positive_deletions=sum(r['net'] for r in select(jack,group=g,ref=ref)))
                for key in ['outcome','clean_outcome']:
                    q.update({key+'_'+v:sum(r[key]==v for r in z) for v in ['improve','overshoot','away','equal']})
                summary.append(q)
    assert len(results)==144 and len(cells)==72 and len(jack)==36
    write_csv(E7/'direction.csv',results)
    write_csv(E7/'direction_material.csv',cells)
    write_csv(E7/'direction_summary.csv',summary)
    write_csv(E7/'omissions.csv',jack)
    # Earlier published endpoints had one fine step, a different experimental run.
    # Comparison of accuracy only. This table cannot support a same-card speed comparison.
    with (U/'localfield/evidence/scores.csv').open() as f:
        old=list(csv.DictReader(f))
    history=[]
    for a in select(table,group='old',arm='A'):
        b=unique(old,group='old',arm='A',target=a['target'],snr=a['snr'])
        r=dict(target=a['target'],snr=a['snr'])
        for k in ['rel_l2','iou_30','native_l2','native_iou','h1_sigma','h2_sigma','joint4','fine4','waves','core_mean','core_iou','void_excess','air_rate']:
            if a.get(k) and b.get(k):
                r['current_'+k]=float(a[k])
                r['previous_'+k]=float(b[k])
                r['change_'+k]=float(a[k])-float(b[k])
        history.append(r)
    assert len(history)==12
    write_csv(E7/'history.csv',history)
    print('12 materials, 3 controls, 2 bands, 2 conditions. History 6 pairs x 2 SNRs.')
if __name__=='__main__':run()
