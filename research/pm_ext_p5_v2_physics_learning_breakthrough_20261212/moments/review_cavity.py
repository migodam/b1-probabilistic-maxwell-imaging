"""Independent arithmetic review of 48 original endpoint arrays. Run after the PEC forecast seal."""
from pathlib import Path
import json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[3]
U=Path(__file__).resolve().parents[1]
Z=U/'cavity_moments'
ST=ROOT/'.artifacts'/U.name/'cavity_moments'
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
def modal():
    assert json.loads((ST/'seal.json').read_text())['complete']
    check={(q['object_id'],q['band']):q for q in csv.DictReader((Z/'visibility.csv').open()) if q['subset']=='active'}
    with np.load(ST/'materials.npz') as a,np.load(ST/'predictions.npz') as p:
        m=a['m0'][:,0].reshape(12,216);ids=p['ids']
    good=(m>0)&(m<4)
    # The Walsh span can also be computed as an orthogonal complement.
    x=2.*np.indices((2,2,2)).reshape(3,8).T-1
    P=x@x.T/8.;Q=np.eye(8)-1./8-P
    stats=[]
    with np.load(ST/'block_gram.npz') as g:
        for k in ('fit','h1','h2'):
            h=g[k]
            assert h.shape==(12,216,8,8)
            e=sum(((h*t).sum((2,3))*good).sum(1) for t in (P,Q))
            s=((h*P).sum((2,3))*good).sum(1)/e
            for name,v in zip(ids,s):
                err=abs(v-float(check[name,k]['main']))
                assert err<1.e-10
                stats.append(dict(object_id=name,band=k,first_share=v,error=err))
            print(k,'median',np.median(s[:6]),np.median(s[6:]))
    with (Path(__file__).parent/'evidence/cavity_modes.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(stats[0]),lineterminator='\n')
        w.writeheader();w.writerows(stats)
if __name__=='__main__':main();modal()
