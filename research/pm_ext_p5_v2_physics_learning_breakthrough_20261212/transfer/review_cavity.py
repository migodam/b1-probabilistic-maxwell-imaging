"""Independent arithmetic review of 60 original endpoint arrays. Run after the PEC forecast seal."""
from pathlib import Path
import json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[3]
U=Path(__file__).resolve().parents[1]
Z=U/'cavity_transfer'
ST=ROOT/'.artifacts'/U.name/'cavity_transfer'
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
    assert len(source)==60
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

    for g,heading in enumerate(['replay','new']):
        print(heading)
        for ref in ['C0','N','D','I']:
            dif=[]
            for n in range(6):
                comp=[next(r for r in result if r['object_id']==p['ids'][n+6*g] and r['arm']==m) for m in ['B',ref]]
                dif.append([comp[0][k]-comp[1][k] for k in ['fine_rel_l2','fine_iou','h1','h2']])
            array=np.asarray(dif)
            print(ref,'d(B-ref)',np.round(array.mean(0),6),'wins',np.sum(array*[1,-1,1,1]<0,0))
    parts=[]
    for n,obj in enumerate(p['ids']):
        i=n%6
        g=n//6
        errors=[]
        for idx in (3,4):
            assert p['arms'][idx]==('I' if idx==3 else 'B')
            res=p['h2'][n,idx]-data[g]['h2_raw'][i]
            errors.append(res[:,*np.triu_indices(4)]/.0002)
        c=np.array(errors)
        delta=c[0]-c[1]
        def gap(a):return float(np.mean(np.abs(a[0])**2)-np.mean(np.abs(a[1])**2))
        avg=c.mean(axis=1,keepdims=True)
        full,constant,centered=gap(c),gap(avg),gap(c-avg)
        assert abs(full-constant-centered)<2.e-9
        # Minimum common change in the measured vector needed for a tie, in noise units.
        cstar=full/(2*np.sqrt(np.mean(np.abs(delta)**2))) if delta.any() else None
        parts.append(dict(object_id=obj,panel=['R','T'][g],benefit_squared=full,constant=constant,
                          centered=centered,signed_tie_rms=cstar))
    for name in ['R','T']:
        q=[r for r in parts if r['panel']==name]
        print(name,*[(k,sum(r[k]>0 for r in q),round(np.median([r[k] for r in q]),6)) for k in list(q[0])[2:]])
    with (Path(__file__).parent/'evidence/cavity_mode_review.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(parts[0]),lineterminator='\n')
        w.writeheader();w.writerows(parts)
if __name__=='__main__':main()
