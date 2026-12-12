"""Development-only selection and material-wise leave-one-out recomputation."""
import csv,sys,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
D=Path(__file__).resolve().parent;U=D.parent
J=U.parents[1]/'.artifacts'/U.name
G=J/D.name;E=D/'evidence'
sys.path.insert(0,str(U/'native'))
from validate import stats
ids=list(range(15))
def dump(fn,rows):
    with (E/f'{fn}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def prepare():
    a=[]
    with (U/'trajectory/evidence/validation.csv').open() as f:
        for old in csv.DictReader(f):
            if (int(old['code']),int(old['step']))!=(1,2):continue
            v={k:(x if k=='family' else int(x) if k in ('idx','snr','code','step') else float(x)) for k,x in old.items()}
            v.update(code=0,step=1,source='V:trajectory_1_2',physical_steps=2)
            a.append(v)
    assert sorted(q['idx'] for q in a)==ids
    for i in ids:
        with np.load(J/f'data/val/{i:04}.npz') as label:
            assert int(label['seed'])==250622000+i
            for code in (1,2):
                p=G/f'dev/val{i:02}_b{code}.npz'
                log=json.loads(p.with_suffix('.json').read_text())
                assert log['idx']==i and log['code']==code and log['snr']==int(label['snr']) and log['sigma']==float(label['sigma'])
                with np.load(p) as r:
                    assert max(log['coarse']['checks']+log['block']['checks'])<2e-10
                    for k in ('coarse','block','native'):
                        assert all(record['error']<1e-5 for record in log[k]['audits'])
                    if code==1:
                        base=r['base_material']
                    else:
                        assert np.array_equal(base,r['base_material'])
                    for t in (1,2,3):
                        s='u'+str(t)
                        z=stats(r,s,label)
                        ep=log['native']['endpoints'][s]
                        assert ep['readout_error']<=1.e-5
                        assert log['native']['steps'][t-1]['fit_now']==ep['fit']
                        a.append(dict(idx=i,family=str(label['family']),snr=int(label['snr']),code=code,step=t,**z,
                            source='moments',physical_steps=t,risk=ep['risk'],risk_raw=ep['risk_raw'],forecast_s=ep['forecast_s'],fit=ep['fit'],cumulative_wall_s=log['saved_s']))
    return a
def row(a,i,c,t):
    matches=sorted((r for r in a if r['idx']==i and r['code']==c),key=lambda r:r['step'])
    if t:return matches[t-1]
    return next((r for r in matches if r['fit']<=2.5),matches[-1])
def choose(a):
    vec=[];ix=sorted(set(v['idx'] for v in a))
    for c,t in [(0,1)]+[(c,t) for c in (1,2) for t in (1,2,3,0)]:
        subset=[row(a,i,c,t) for i in ix]
        x=dict(b=2 if c else 3,t=(t or 3) if c else 2,code=c,adaptive=int(t==0),n=len(ix),mean_steps=np.mean([v['physical_steps'] for v in subset]))
        for key in 'native_l2 native_iou h1 h2 worst l2 iou fit'.split():
            x[key]=float(np.mean([v[key] for v in subset]))
        if c:
            base=vec[0]
            ratios=[(1.-x[k])/(1.-base[k]) if k=='native_iou' else x[k]/base[k] for k in ('native_l2','native_iou','h1','h2')]
            x['excess']=float(sum(max(0.,v-1.) for v in ratios));x['eligible']=int(x['excess']==0.)
            x['cost']=float(np.mean(ratios)+.02*(x['mean_steps']-1))
        vec.append(x)
    winner=min(vec[1:],key=lambda x:(x['excess'],x['cost'],x['mean_steps'],x['adaptive'],x['code']))
    for v in vec:v['selected']=int(v is winner)
    return vec,winner
if __name__=='__main__':
    a=prepare();dump('validation',a)
    groups,win=choose(a);dump('selection',groups)
    folds=[]
    for i in ids:
        _,q=choose([r for r in a if r['idx']!=i])
        test=row(a,i,q['code'],0 if q['adaptive'] else q['t'])
        folds.append(dict(omitted=i,**q,**{'held_'+k:test[k] for k in ('worst','native_l2','native_iou','h1','h2','step')}))
    dump('folds',folds)
    lock=dict(block=2,step=win['t'],adaptive=bool(win['adaptive']),code=win['code'],eligible=win['eligible'],
              layers=6,k=18,dev=ids,arms=dict(old=['A','C','X','V','RAW','CAL'],moment=['A','C','X','V'],stress=['A']))
    dest=E/'lock.json'
    if dest.exists():
        old=json.loads(dest.read_text());old.pop('time')
        assert old==lock
    else:dest.write_text(json.dumps(dict(**lock,time=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
    print(win,[(r['code'],r['t'],r['adaptive']) for r in folds])
