"""Offline arithmetic audit of public aggregate data. Requires NumPy, no measured records."""
from pathlib import Path
import numpy as np
import csv, json
from collections import defaultdict

D=Path(__file__).resolve().parent/'evidence'
def load(stem):
    with (D/(stem+'.csv')).open() as f:return list(csv.DictReader(f))
def audit():
    current=load('summary')
    archive=load('historical')
    assert len(current)==26 and len(archive)==6
    who=lambda r: (r['target'],r['phase'],r['arm'])
    rows={who(r):r for r in current+archive}
    assert len(rows)==len(current)+len(archive)
    labels={'TwoCubes':('target-01',1.35),'CubeSpheres':('target-03',1.60)}
    tone=defaultdict(list)
    for r in load('held_by_frequency'):tone[who(r)+(r['group'],)].append(r)
    assert len(tone)==5*len(rows)
    discrepancies=defaultdict(float)
    def check(name,x,y,tol=1e-8):
        diff=abs(float(x)-float(y))
        assert diff<tol,(name,x,y)
        discrepancies[name]=max(diff,discrepancies[name])
    def norm(x):return np.linalg.norm(x)
    with np.load(D/'materials.npz') as z:
        for (name,phase,arm),r in rows.items():
            label,chi=labels[name]
            x=z[f'{label}_{phase}_{arm}']
            truth=z[label+'_ref']
            frac=truth/chi
            est=(x>=.5)
            check('contrast_relative',norm(x-truth)/norm(truth),r['real_contrast_relative_l2'])
            check('RMSE',norm(x-truth)/np.sqrt(x.size),r['real_permittivity_rmse'])
            pure=(frac>=1-1e-12);air=(frac<=1e-12)
            if np.any(pure):check('inside',norm((x-truth)[pure])/np.sqrt(pure.sum()),r['inside_pure_real_permittivity_rmse'])
            if np.any(air):check('outside',norm(x[air])/np.sqrt(air.sum()),r['outside_pure_real_permittivity_rms_over_air'])
            intersection=frac[est].sum()
            check('volume_IoU',intersection/(est.sum()+frac.sum()-intersection),r['iou_in_box'])
            for group,expected in [('cross_only',13),('in_pp',1),('in_tp',1),('out_pp',3),('out_tp',3)]:
                parts=tone[who(r)+(group,)]
                assert len(parts)==expected
                n=np.array([float(v['n']) for v in parts])
                err=np.array([float(v['rms']) for v in parts])
                rel=np.array([float(v['rel']) for v in parts])
                assert int(n.sum())==int(r[group+'_n'])
                check('wave_pooling',norm(err*np.sqrt(n))/norm((err/rel)*np.sqrt(n)),r[group+'_rel'])
        for q in load('proposal_effects'):
            target=q['target'];phase=q['phase']
            assert float(q['start_distance'])==0
            a,b=(z[f"{target}_{phase}_{q[k]}"] for k in ('arm','reference'))
            check('paired_material_change',norm(a-b)/norm(b),q['selected_distance'])
    checkpoints=load('matched_steps')
    finals=[q for q in checkpoints if q['final']=='True']
    assert len(finals)==22
    for q in finals:
        r=rows[who(q)]
        check('readout_agreement',q['rel'],r['out_tp_rel'],1e-5)
        check('selected_time',q['wall'],r['best_s'])
    for q in load('fine48'):
        check('readout_reference',q['rel24'],rows[who(q)]['out_tp_rel'])
        assert float(q['residual48'])<=1e-5
    for r in current:
        assert float(r['best_s'])<210
        assert max(float(r[k]) for k in ('train_max','readout_max'))<=1e-5
    for q in load('paired'):
        t,phase,a=who(q)
        b=q['against']
        ref=('first','Native') if b=='Native' else (('archive','dbim_continuation') if b=='archive' else (phase,b))
        r,s=rows[who(q)],rows[(t,*ref)]
        for k,diff in q.items():
            if not k.startswith('delta_') or diff=='':continue
            check('comparison',float(r[k[6:]])-float(s[k[6:]]),diff)
    with np.load(D/'eigenvalues.npz') as z:
        for r in load('spectrum'):
            for label in ('open','loaded'):
                for name in ('CIE','Born','DR_support'):
                    values=z['_'.join([r['target'],r['arm'],label,name])]
                    assert len(values)==int(r['dimension'])
                    check('radius',abs(values).max(),r[label+'_rho_'+name])
    directions=load('directional_transfer')
    transfer=[]
    for name in labels:
        for phase in ('first','h1'):
            for method,control in [('Port-Cayley','Cayley'),('Port-CIE','Soft-CIE')]:
                q=dict(target=name,phase=phase,arm=method,reference=control)
                def one(a):return (name,phase,a)
                def point(arm,n):
                    found=[r for r in checkpoints if who(r)==one(arm) and int(r['index'])==n]
                    if len(found)!=1:return None
                    return float(found[0]['rel'])
                for n in (0,3,6,12,20):
                    u=point(method,n);v=point(control,n)
                    q[f'delta_{n}']=(u-v) if u is not None and v is not None else None
                check('matched_start',q['delta_0'],0.)
                q['delta_terminal']=float(rows[one(method)]['out_tp_rel'])-float(rows[one(control)]['out_tp_rel'])
                for kind in ('TP-Tx','Rx'):
                    def angular(arm):
                        return {(r['az'],r['polar']):float(r['relative']) for r in directions
                                if who(r)==one(arm) and r['kind']==kind}
                    u,v=angular(method),angular(control)
                    assert len(u)==(81 if kind=='TP-Tx' else 36) and u.keys()==v.keys()
                    diff=np.array([u[k]-v[k] for k in u])
                    q[kind+'_wins']=int((diff<0.).sum())
                    q[kind+'_median_delta']=float(np.median(diff))
                    q[kind+'_wins_fraction']=float(np.mean(diff<0.))
                transfer.append(q)
    with (D/'feedback_delta.csv').open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(transfer[0]))
        out.writeheader();out.writerows(transfer)
    agenda=load('clock')
    assert len(agenda)==len(current)
    assert all(float(a['end'])<=float(b['start']) for a,b in zip(agenda,agenda[1:]))
    return dict(physical_objects=len(labels),current=len(current),historical=len(archive),matched_states=len(checkpoints),
                pooled_groups=len(tone),max_discrepancy=dict(discrepancies))
if __name__=='__main__':
    s=json.dumps(audit(),indent=1,allow_nan=False)
    (D/'public_verification.json').write_text(s+'\n')
    print(s)
