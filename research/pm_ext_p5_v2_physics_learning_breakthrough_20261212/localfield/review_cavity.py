"""Independent arithmetic review of 48 original endpoint arrays. Run after the PEC forecast seal."""
from pathlib import Path
import json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[3]
U=Path(__file__).resolve().parents[1]
Z=U/'cavity_localfield'
ST=ROOT/'.artifacts'/U.name/'cavity_localfield'
def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files if k in ['u','h1','h2','truth_fine','h1_raw','h2_raw','ids','arms']}
def main():
    seal=json.loads((ST/'seal.json').read_text())
    assert seal['complete'] and seal['prediction_seal']
    p=load(ST/'predictions.npz')
    old=ROOT/'.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal/sealed.npz'
    data=[load(old),load(ST/'confirmation/sealed.npz')]
    source={(r['object_id'],r['arm']):r for r in csv.DictReader((Z/'scores.csv').open())}
    assert len(source)==48
    result=[]
    for n,obj in enumerate(p['ids']):
        t=data[n//6];i=n%6
        gt=t['truth_fine'][i]
        for m,model in enumerate(p['arms']):
            ref=source[obj,model]
            u=p['u'][n,m]
            f=u>=.35;h=gt>=.35
            assert u.max()<=4+1.e-9 and u.min()>=-1.e-9
            r=dict(fine_rel_l2=np.linalg.norm(u-gt)/np.linalg.norm(gt),fine_iou=np.sum(f&h)/np.sum(f|h))
            for k in ('h1','h2'):
                d=p[k][n,m]-t[k+'_raw'][i]
                if k=='h2':d=d[:,*np.triu_indices(4)]
                assert d.size==(8 if k=='h1' else 80)
                r[k]=np.sqrt(np.vdot(d,d).real/d.size)/.0002
            delta=max(abs(float(ref[k])-v) for k,v in r.items())
            result.append(dict(object_id=obj,arm=model,maximum_absolute_difference=delta,**r))
    high=max(r['maximum_absolute_difference'] for r in result)
    print('Independent review',len(result),'maximum difference',high)
    assert high<1.e-8
    with (Path(__file__).parent/'evidence/cavity_review.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        out.writeheader();out.writerows(result)
if __name__=='__main__':main()
