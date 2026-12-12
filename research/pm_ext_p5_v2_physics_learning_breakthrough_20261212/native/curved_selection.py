"""Curvature study. Negative results retain the already selected policy."""
from validate import X,J,E,emit,stats
import csv,json,numpy as np
from datetime import datetime,timezone
def main():
    saved=json.loads((E/'chosen.json').read_text())
    assert saved['strength']==10 and saved['step']==2
    incumbent=next(r for r in csv.DictReader((E/'selection.csv').open()) if r['chosen']=='1')
    rows=[]
    for i in (1,3,5,7,9,0,2):
        with np.load(J/f'data/val/{i:04}.npz') as z:
            for k in (1,10):
                path=J/f'native/dev/val{i:02}_k{k}_repair.npz'
                log=json.loads(path.with_suffix('.json').read_text())
                assert log['curvature']==k and log['strength']==10 and log['pde']<1.e-5
                with np.load(path) as p:
                    for pref,a in log['endpoints'].items():
                        rows.append(dict(index=i,family=str(z['family']),snr=int(z['snr']),curvature=k,step=int(pref[1:]),
                               fit=a['fit'],**stats(p,pref,z),accepted=a['accepts'],update_s=a['native_s'],readout_s=a['forecast_s']))
    assert len(rows)==42
    runs=[];fields=list(rows[0])[5:]
    base=dict(curvature=0,step=2,**{k:float(incumbent[k]) for k in fields},eligible=1)
    for k in (1,10):
        for it in (1,2,3):
            items=[s for s in rows if (s['curvature'],s['step'])==(k,it)]
            assert len(items)==7
            r=dict(curvature=k,step=it,**{f:float(np.mean([v[f] for v in items])) for f in fields})
            r['eligible']=int(r['native_l2']<=base['native_l2']+.005 and r['native_iou']>=base['native_iou']-.005 and r['update_s']<=16 and r['worst']<=base['worst']*.975)
            runs.append(r)
    elig=[r for r in runs if r['eligible']]
    winner=base
    if elig:
        opt=min(r['worst'] for r in elig)
        winner=min([r for r in elig if r['worst']<=1.025*opt],key=lambda r:(r['step'],r['worst'],r['curvature']))
    allrows=[base]+runs
    for r in allrows:
        r['chosen']=int(r is winner)
        print(*(round(v,5) for v in r.values()))
    emit('curves',rows);emit('curve_selection',allrows)
    choice=dict(step=winner['step'],strength=saved['strength'],curvature=winner['curvature'],utc=datetime.now(timezone.utc).isoformat())
    path=E/'final_choice.json'
    if not path.is_file():path.write_text(json.dumps(choice,indent=2)+'\n')
    else:assert all(json.loads(path.read_text())[k]==choice[k] for k in ('step','strength','curvature'))
if __name__=='__main__':main()
