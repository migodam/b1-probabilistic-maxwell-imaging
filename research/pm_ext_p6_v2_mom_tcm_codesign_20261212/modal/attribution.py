"""Post-hoc parity error decomposition for sealed endpoint estimates only."""
from common import *
import argparse, csv
def norm2(x):return float(np.vdot(x,x).real)
def parity(a):return (a+a[:,:,::-1])*.5,(a-a[:,:,::-1])*.5
def lift(x):
    assert x.shape in ((5,5,5),(12,12,12))
    for axis in range(3):x=np.repeat(x,60//x.shape[axis],axis=axis)
    return x
def measures(estimate,truth):
    x=lift(estimate.reshape(5,5,5)); y=lift(truth)
    oracle=lift(y.reshape(5,12,5,12,5,12).mean(axis=(1,3,5)))
    ec,oc=parity(x); et,ot=parity(y); ep,op=parity(oracle)
    den=norm2(y); total=norm2(x-y)/den
    even,odd=norm2(ec-et)/den,norm2(oc-ot)/den
    floor_e,floor_o=norm2(ep-et)/den,norm2(op-ot)/den
    fit_e,fit_o=norm2(ec-ep)/den,norm2(oc-op)/den
    assert abs(total-even-odd)<1e-12 and abs(even-floor_e-fit_e)<1e-12 and abs(odd-floor_o-fit_o)<1e-12
    return dict(rel=np.sqrt(total),mse=total,even=even,odd=odd,floor_even=floor_e,floor_odd=floor_o,
                excess_even=fit_e,excess_odd=fit_o,truth_odd=norm2(ot)/den,estimate_odd=norm2(oc)/den,
                even_only_5grid_min=np.sqrt(floor_e+norm2(ot)/den),
                any_5grid_min=np.sqrt(floor_e+floor_o),mirror_rel=np.sqrt(norm2(x-y[:,:,::-1])/den))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='*',help='additional sealed runs e.g. B_new')
    args=p.parse_args()
    t=now();data=ROOT.parent/'data'/'runs'
    pa=np.load(KERNEL/'data'/'parents.npz')
    arms=['B_baseline','B_original','B_fin','B_kite']+args.arms
    rows=[];out=[];bases={}
    for arm in arms:
        tag=arm.split('_',1)[0]
        base={'C':'B','E':'D'}.get(tag,tag)+'_baseline'
        if arm!=base and base not in bases:raise ValueError(f'Missing matched reference {base} before {arm}')
        limit=150 if tag in ('D','E') else 60
        stem=data/(arm+'_6')/f'n5_r1_l{limit}_main'
        x=np.load(str(stem)+'.npz')['x'];assert x.shape==(6,125)
        score=Path(str(stem)+'_scores.csv')
        sr=list(csv.DictReader(score.open())) if score.exists() else []
        batch=[]
        for k in range(6):
            r=measures(x[k],pa['fine'][k])
            if sr:
                assert int(sr[k]['id'])==k+1
                diff=abs(float(sr[k]['rel'])-r['rel'])
                assert diff<1e-12
            else:diff=np.nan
            e=r['even'];o=r['odd']
            ref=bases[base][k] if arm!=base else r
            de,do=ref['even']-e,ref['odd']-o
            batch.append(dict(arm=arm,base=base,limit=limit,id=k+1,name=pa['names'][k],**r,
                even_gain=de,odd_gain=do,gain=de+do,score_abs=diff))
        if arm==base:bases[base]=batch
        rows.extend(batch)
        def vals(k):return np.array([v[k] for v in batch])
        for k in ('even','odd','gain','odd_gain','even_gain'):
            assert np.all(np.isfinite(vals(k)))
        delta=vals('gain').mean()
        out.append(dict(arm=arm,base=base,limit=limit,median_rel=np.median(vals('rel')),wins=(vals('gain')>0).sum(),
            wins_even=(vals('even_gain')>0).sum(),wins_odd_gt_1e_minus_7=(vals('odd_gain')>1e-7).sum(),
            better_than_even_bound=(vals('rel')<vals('even_only_5grid_min')).sum(),
            **{'mean_'+k:vals(k).mean() for k in ('mse','even','odd','floor_even','floor_odd','excess_even','excess_odd',
                   'truth_odd','estimate_odd','gain','even_gain','odd_gain')},
            fraction_odd=vals('odd_gain').mean()/delta if abs(delta)>1e-12 else np.nan,
            max_score_abs=vals('score_abs').max()))
    table('attribution.csv',rows);table('attribution_summary.csv',out)
    save('attribution_cost.json',dict(**cost(t),arms=arms))
if __name__=='__main__':main()
