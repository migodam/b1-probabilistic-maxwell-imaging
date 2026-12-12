"""Select the number of physical trials only from seven development objects."""
import csv,sys,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
D=Path(__file__).resolve().parent;U=D.parent
J=U.parents[1]/'.artifacts'/U.name
G=J/D.name;E=D/'evidence'
sys.path.insert(0,str(U/'native'))
from validate import stats
ids=[0,1,2,3,5,7,9]
def dump(fn,rows):
    with (E/f'{fn}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def prepare():
    a=[]
    for i in ids:
        with np.load(J/f'data/val/{i:04}.npz') as label:
            prev=G.parent/f'denoise/dev/val{i:02}_b5_k18.npz'
            for b in (0,2,3,5):
                p=prev if not b else G/f'dev/val{i:02}_b{b}.npz'
                log=json.loads(p.with_suffix('.json').read_text())
                assert log['idx']==i
                with np.load(p) as r:
                    for t in ([1,2] if b else [1]):
                        s='u'+str(t)
                        z=stats(r,s,label)
                        if b:
                            assert max(log['coarse']['checks']+log['block']['checks'])<2e-10
                            for k in ('coarse','block','native'):
                                assert all(record['error']<1e-5 for record in log[k]['audits'])
                            ep=log['native']['endpoints'][s]
                            assert ep['readout_error']<=1.e-5
                        else:ep=log['endpoints'][s]
                        a.append(dict(idx=i,family=str(label['family']),snr=int(label['snr']),block=b,step=t,**z,
                                      forecast_s=ep['forecast_s'],fit=ep['fit']))
    return a
def choose(a):
    vec=[]
    for b,t in [(0,1)]+[(b,t) for b in (2,3,5) for t in (1,2)]:
        r=[v for v in a if v['block']==b and v['step']==t]
        assert len(set(v['idx'] for v in r))==len(r)
        x=dict(b=b,t=t,n=len(r))
        for key in 'native_l2 native_iou h1 h2 worst l2 iou fit'.split():
            x[key]=float(np.mean([v[key] for v in r]))
        if b:
            j=vec[0]
            x['excess']=sum(max(0.,v-1.) for v in [(x['native_l2']-j['native_l2'])/.01,
               (j['native_iou']-x['native_iou'])/.01,10.*(x['worst']/j['worst']-1.)])
            x['eligible']=int(x['excess']==0.)
        vec.append(x)
    win=min(vec[1:],key=lambda x:(x['excess'],x['b']+x['t'],x['worst'],x['native_l2'],x['b']))
    for v in vec:v['selected']=int(v is win)
    return vec,win
if __name__=='__main__':
    a=prepare();dump('validation',a)
    groups,win=choose(a);dump('selection',groups)
    folds=[]
    for i in ids:
        _,q=choose([r for r in a if r['idx']!=i])
        test=next(r for r in a if r['idx']==i and (q['b'],q['t'])==(r['block'],r['step']))
        folds.append(dict(omitted=i,**q,held_worst=test['worst'],held_l2=test['native_l2'],held_iou=test['native_iou']))
    dump('folds',folds)
    r=dict(block=win['b'],step=win['t'],eligible=win['eligible'],layers=6,k=18,dev=ids,
        arms=dict(old=['A','C','X','RAW','CAL'],seam=['A','C','X'],stress=['A']))
    dest=E/'lock.json'
    if dest.exists():
        old=json.loads(dest.read_text());old.pop('time')
        assert old==r
    else:
        dest.write_text(json.dumps(dict(**r,time=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
    print(win,[(r['b'],r['t']) for r in folds])
