"""Audit B with NumPy only, independently of solver code or archived scores."""
import csv, os
from pathlib import Path
import numpy as np
BASE=Path(os.getenv('PM_B_RESULTS',str(Path(__file__).resolve().parent)))

def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2))

def upper(x):
    return x[...,*np.triu_indices(x.shape[-1])]

def mat(x,t,vol):
    obj=t>=.35
    pred=x>=.35
    return dict(rel_l2=np.linalg.norm(x-t)/np.linalg.norm(t),
       inside_rel_l2=np.linalg.norm((x-t)[obj])/np.linalg.norm(t[obj]),bg_rms=rms(x[~obj]),
       truth_volume=obj.sum()*vol,pred_volume=pred.sum()*vol,
       volume_ratio=pred.sum()/obj.sum(),iou=(pred&obj).sum()/(pred|obj).sum())

def load_table(name):
    with (BASE/name).open() as fp:
        return list(csv.DictReader(fp))

def decomposition(a,rows,keys):
    """Post-score paired dose contrast. The generator labels are used only here."""
    out=[]
    for i in range(6):
        truth=a['truth'][i].ravel()
        for arm in ('v8','thermal','restart','eta','fgls'):
            def estimate(case):
                row=next(r for r in rows if r['i']==str(i) and r['case']==case
                      and r['arm']==arm and r['budget']=='work45')
                return a['x'][keys.index(row['key'])].ravel()
            base=estimate('paired_16')
            changed=estimate('switch_error_16')
            shift=changed-base
            e=base-truth
            norm2=truth@truth
            tr=np.sqrt(norm2)
            u=(e@e)/norm2
            v=(shift@shift)/norm2
            cross=2*e@shift/norm2
            y=np.linalg.norm(changed-truth)/tr
            assert abs(y*y-u-v-cross)<1e-12
            row=dict(i=i,arm=arm,truth_norm=tr,exact_error=np.sqrt(u),drift_error=y,
                 paired_shift=np.sqrt(v),shift_abs=np.linalg.norm(shift),cross=cross,
                 exact_norm_ratio=np.linalg.norm(base)/tr,drift_norm_ratio=np.linalg.norm(changed)/tr,
                 exact_gain=(base@truth)/norm2,drift_gain=(changed@truth)/norm2)
            out.append(row)
    with (BASE/'b_decomposition.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,list(out[0]));wr.writeheader();wr.writerows(out)

def main():
    rows=load_table('b_objects.csv')
    groups=load_table('b_summary.csv')
    assert len(rows)==168 and len(groups)==28
    worst=0.
    with np.load(BASE/'b_arrays.npz',allow_pickle=False) as src:
        a={k:v for k,v in src.items()}
    keys=list(a['key'])
    assert len(keys)==len(set(keys))
    for r in rows:
        n=keys.index(r['key'])
        i=int(r['i'])
        assert int(a['i'][n])==i
        x=a['x'][n]
        y=x.repeat(2,0).repeat(2,1).repeat(2,2)
        scores=mat(x,a['truth'][i],float(a['cell_volume']))
        scores.update({'fine_'+k:v for k,v in mat(y,a['truth_fine'][i],float(a['cell_volume'])/8.).items()})
        for channel in ('h1','h2'):
            metric=upper if channel=='h2' else np.asarray
            for wave,title in [('raw','noisy'),('clean','clean')]:
                scores[channel+'_'+title+'_sigma']=rms(metric(a[channel][n]-a[channel+'_'+wave][i]))/a['holdout_sigma']
        for wave,title in [('raw','noisy'),('clean','clean')]:
            scores['train_'+title+'_sigma']=rms(upper(a['prediction'][n]-a['target_'+wave][i]))/a['target_sigma']
        worst=max(worst,*[abs(float(r[k])-v) for k,v in scores.items()])
    for g in groups:
        block=[r for r in rows if all(r[k]==g[k] for k in ('arm','case','budget'))]
        assert len(block)==6 and len({r['object_id'] for r in block})==6
        for k in ('rel_l2','fine_rel_l2','inside_rel_l2','bg_rms','volume_ratio','h1_noisy_sigma','h2_noisy_sigma'):
            worst=max(worst,abs(float(g[k])-np.median([float(r[k]) for r in block])))
    assert worst<1e-10,worst
    decomposition(a,rows,keys)
    print(f'B verified {len(keys)} saved estimates, {len(rows)} budget rows, {len(groups)} six-object means of middle order statistics. Max discrepancy {worst:.3e}')

if __name__=='__main__':
    main()
