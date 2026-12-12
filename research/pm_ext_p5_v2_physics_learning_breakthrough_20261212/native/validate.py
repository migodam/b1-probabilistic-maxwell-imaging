"""Only independently generated development objects. Empirical termination fixed before online execution."""
import csv,json,statistics,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
X=Path(__file__).resolve().parent;U=X.parent;J=U.parents[1]/'.artifacts'/U.name
E=X/'evidence'
def emit(name,rows):
    with (E/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def wt(a,b):
    return np.linalg.norm(a-b)/(np.linalg.norm(b)+1.e-24)
def iou(a,b):
    i=a>=.30;j=b>=.30
    return float((i&j).sum()/(i|j).sum())
def stats(p,pref,z):
    x,f=p[pref+'_x'],p[pref+'_material']
    assert np.max(abs(x-f.reshape(12,2,12,2,12,2).mean((1,3,5))))<1.e-10
    out=dict(l2=wt(x,z['x12']),iou=iou(np.kron(x,np.ones((2,)*3)),z['x24']),native_l2=wt(f,z['x24']),native_iou=iou(f,z['x24']))
    for k in ('h1','h2'):
        err=p[pref+'_'+k]-z[k]
        if k=='h2':
            a,b=np.triu_indices(4);err=err[...,a,b]
        out[k]=np.linalg.norm(err)/np.sqrt(2*err.size)/z['sigma']
    out['worst']=max(out['h1']/9,out['h2']/12)
    return out
def main():
    rows=[]
    for i in (1,3,5,7,9,0,2):
        zpath=J/f'data/val/{i:04}.npz'
        seed=J/'refinement/dev'/('cuda' if i%2 else '')/'m100_scaled_7'/zpath.name
        with np.load(zpath) as z,np.load(seed) as rec:
            inp=dict(index=i,family=str(z['family']),snr=int(z['snr']))
            rows.append(dict(**inp,strength=0,step=0,fit=json.loads(seed.with_suffix('.json').read_text())['endpoints']['n5']['fit'],
                 **stats(rec,'n5',z),accepted=0,update_s=0,readout_s=0))
            for strength in (2,10,50):
                src=J/f'native/dev/val{i:02}_k{strength}.npz'
                if not src.is_file():continue
                d=json.loads(src.with_suffix('.json').read_text())
                with np.load(src) as p:
                    assert np.array_equal(p['native_history'][0],rec['n5_material'])
                    for pref,a in d['endpoints'].items():
                        rows.append(dict(**inp,strength=strength,step=int(pref[1:]),fit=a['fit'],**stats(p,pref,z),
                             accepted=a['accepts'],update_s=a['native_s'],readout_s=a['forecast_s']))
    groups=[]
    for k,t in sorted(set((r['strength'],r['step']) for r in rows)):
        q=[r for r in rows if r['strength']==k and r['step']==t]
        g=dict(strength=k,step=t,count=len(q),**{s:float(np.mean([r[s] for r in q])) for s in list(rows[0])[5:]})
        g.update(eligible=int(len(q)==7 and g['native_l2']<=(groups[0] if groups else g)['native_l2']+.01 and
                                     g['native_iou']>=(groups[0] if groups else g)['native_iou']-.01))
        print(k,t,len(q),*(round(g[v],4) for v in ('l2','iou','native_l2','native_iou','h1','h2','worst','fit','accepted','update_s','eligible')))
        groups.append(g)
    if len(rows)==91:
        emit('validation',rows)
        good=[v for v in groups[1:] if v['eligible']]
        if not good:good=[min(groups[1:],key=lambda a:max(a['native_l2']-groups[0]['native_l2'],groups[0]['native_iou']-a['native_iou']))]
        best=min(a['worst'] for a in good)
        win=min((a for a in good if a['worst']<=best*1.025),key=lambda a:(a['step'],a['worst'],a['strength']))
        for r in groups:r['chosen']=int(r is win)
        emit('selection',groups)
        print('chosen',win)
        choice=dict(step=win['step'],strength=win['strength'],utc=datetime.now(timezone.utc).isoformat())
        p=E/'chosen.json'
        if not p.exists():p.write_text(json.dumps(choice,indent=2)+'\n')
        else:assert all(json.loads(p.read_text())[k]==choice[k] for k in ('step','strength'))
if __name__=='__main__':main()
