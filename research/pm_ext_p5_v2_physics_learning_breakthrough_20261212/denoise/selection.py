"""Development-only scoring and selector. There is no dispatch input from any scored cohort here."""
import sys,os,json,csv,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
D=Path(__file__).resolve().parent;U=D.parent
J=U.parents[1]/'.artifacts'/U.name
sys.path.insert(0,str(U/'native'))
from validate import stats
DEST=D/'evidence'
IDS=(1,3,5,7,9,0,2)
def emit(name,rows):
    with (DEST/(name+'.csv')).open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        out.writeheader();out.writerows(rows)
def source(i):
    return J/'refinement/dev'/('cuda' if i%2 else '')/'m100_scaled_7'/f'{i:04}.npz'
def evaluate():
    rows=[];tr=[]
    for i in IDS:
        seed=source(i)
        with np.load(seed) as pre,np.load(J/f'data/val/{i:04}.npz') as z:
            info=dict(index=i,family=str(z['family']),snr=int(z['snr']))
            for b in (3,5):
                f='n'+str(b)
                rows.append(dict(**info,block=b,strength=0,step=0,**stats(pre,f,z),
                          fit=json.loads(seed.with_suffix('.json').read_text())['endpoints'][f]['fit'],update_s=0.,
                          readout_s=0.,accepted=0,retried=0,repaired=0,accuracy=1))
                for strength in (2,18):
                    loc=J/D.name/'dev'/f'val{i:02}_b{b}_k{strength}.npz'
                    meta=json.loads(loc.with_suffix('.json').read_text())
                    assert (meta['idx'],meta['block'],meta['strength'])==(i,b,strength)
                    assert meta['pde']<=1.e-5
                    prev=meta['trials'][0]['before']
                    with np.load(loc) as q:
                        assert np.array_equal(q['native_history'][0],pre[f+'_material'])
                        assert all(np.isfinite(q[k]).all() for k in q)
                        for t,a in enumerate(meta['trials'],1):
                            assert t==a['trial'] and prev==a['before']
                            assert a['accept']==(a['after']<(1.-1.e-11)*prev)
                            if a['accept']:prev=a['after']
                            else:assert np.array_equal(q['native_history'][t],q['native_history'][t-1])
                            name='u'+str(t);out=meta['endpoints'][name]
                            assert np.array_equal(q['native_history'][t],q[name+'_material'])
                            history=meta['trials'][:t]
                            rows.append(dict(**info,block=b,strength=strength,step=t,**stats(q,name,z),
                                       fit=out['fit'],update_s=out['native_s'],readout_s=out['forecast_s'],
                                       accepted=out['accepts'],retried=sum('repair' in v for v in history),
                                       repaired=sum('repair' in v and v['accept'] for v in history),accuracy=int(meta['pde']<=1.e-5)))
                            tr.append(dict(**info,block=b,strength=strength,**{k:v for k,v in a.items() if not isinstance(v,dict)}))
    assert len(rows)==98 and len(tr)==84
    return rows,tr
def choose(rows,omit=-1):
    groups=[]
    for b,k,t in sorted(set((r['block'],r['strength'],r['step']) for r in rows)):
        records=[r for r in rows if (r['block'],r['strength'],r['step'])==(b,k,t) and r['index']!=omit]
        g=dict(block=b,strength=k,step=t,count=len(records))
        g.update({name:float(np.mean([r[name] for r in records])) for name in list(rows[0])[6:]})
        g['cost_estimate']=3.*g['block']+g['update_s']
        groups.append(g)
    base=next(g for g in groups if (g['block'],g['step'])==(5,0))
    for g in groups:
        excess=max(0.,g['native_l2']-base['native_l2']-.005,base['native_iou']-.005-g['native_iou'],g['update_s']/18.-1.)
        g.update(excess=excess,eligible=int(g['step']>0 and excess==0 and g['accuracy']==1.))
    eligible=[s for s in groups if s['eligible']]
    if not eligible:
        best=min(g['excess'] for g in groups if g['step'])
        eligible=[s for s in groups if s['step'] and s['excess']==best]
    best=min(g['worst'] for g in eligible)
    win=min((s for s in eligible if s['worst']<=best*1.025),
            key=lambda r:(r['cost_estimate'],r['worst'],r['native_l2'],r['step'],r['strength']))
    for g in groups:g['chosen']=int(win is g)
    return groups,win
def safe_write(p,record):
    if p.exists():
        before=json.loads(p.read_text())
        assert dict(before,locked=record['locked'])==record
        return before
    p.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    return record
def main():
    rows,tr=evaluate()
    full,g=choose(rows)
    emit('validation',rows);emit('development_trials',tr);emit('selection',full)
    folds=[]
    for i in IDS:
        _,choice=choose(rows,i)
        pick=next(r for r in rows if r['index']==i and all(r[k]==choice[k] for k in ['block','strength','step']))
        folds.append(dict(**pick,train_worst=choice['worst'],train_eligible=choice['eligible']))
    emit('validation_folds',folds)
    plan=json.loads((U/'native/evidence/lock.json').read_text())
    assert plan['coarse']['coarse']==7
    win={k:g[k] for k in ['block','strength','step','eligible']}
    out=dict(selection=win,coarse=plan['coarse'],arms=dict(old=['A','C','CAL','RAW'],new=['A','C'],offset=['A','C'],
              shift=['A','C'],stress=['A']),diagnostics=dict(G='geometry',I='self',L='phase'),thresholds=plan['thresholds'],
              primary='U',main_case='A',units='old, new and offset exposed. shift first use. each six materials. five stress reused.',
              locked=datetime.now(timezone.utc).isoformat())
    print(safe_write(DEST/'lock.json',out))
    for a in full:print(*(round(a[k],4) for k in ('block','strength','step','native_l2','native_iou','h1','h2','worst','update_s','eligible','chosen')))
if __name__=='__main__':main()
