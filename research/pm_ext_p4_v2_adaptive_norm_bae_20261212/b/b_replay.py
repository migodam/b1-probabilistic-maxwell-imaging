"""Recompute protected endpoint scores from arrays and traces using NumPy only."""
import csv, math, os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path(os.getenv('B2_RESULTS',str(HERE)))
ARMS=('v8','delay','delay8','nominal','forced','guard','adaptive')
GROUP=('budget','nfreq','scene','arm')
METRICS=('rel_l2','fine_rel_l2','h1_noisy_sigma','h2_noisy_sigma')
PRIMARY=('rel_l2','h1_noisy_sigma','h2_noisy_sigma')
def table(name):
    with (BASE/name).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))

def arrays():
    with np.load(BASE/'b_arrays.npz',allow_pickle=False) as a:
        return dict(a)

def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2))

def upper(x):
    return x[(Ellipsis,)+np.triu_indices(x.shape[-1])]

def material(x,t,volume):
    mask=t>=.35
    detected=x>=.35
    return dict(rel_l2=np.linalg.norm(x-t)/np.linalg.norm(t),
       inside_rel_l2=np.linalg.norm((x-t)[mask])/np.linalg.norm(t[mask]),bg_rms=rms(x[~mask]),
       truth_volume=mask.sum()*volume,pred_volume=detected.sum()*volume,
       volume_ratio=detected.sum()/mask.sum(),iou=(detected&mask).sum()/(detected|mask).sum())

def triplet(q):
    return tuple(q[k] for k in GROUP)

def score(q,a,j):
    F=int(q['nfreq'])
    i=int(q['i'])
    token=int(q['token'])
    assert i==a['i'][j]
    x=a['x'][j]
    assert x.shape==(6,6,6) and np.all((x>=0.)&(x<=4.))
    y=x.repeat(2,0).repeat(2,1).repeat(2,2)
    vol=float(a['cell_volume'])
    row=material(x,a['truth'][i],vol)
    row.update({'fine_'+k:v for k,v in material(y,a['truth_fine'][i],vol/8).items()})
    row['gain']=np.sum(x*a['truth'][i])/np.sum(a['truth'][i]**2)
    for key in ('h1','h2'):
        measure=upper if key=='h2' else np.asarray
        for label,mode in [('raw','noisy'),('clean','clean')]:
            r=rms(measure(a[key][j]-a[key+'_'+label][i]))
            row[key+'_'+mode+'_sigma']=r/a['holdout_sigma']
            row[key+'_'+mode+'_rms']=r
    for label,mode in [('raw','noisy'),('clean','clean')]:
        residual=a['prediction'][j,:F]-a['target_'+label][i,:F]
        row['train_'+mode+'_sigma']=rms(upper(residual)/a['target_sigma'][:F,None,None])
    g=a['gamma'][j,:F]
    g0=a['gamma_true'][i,:F]
    gd=a['gamma_declared_by_token'][token,:F]
    row['gamma_rel']=np.linalg.norm(g-g0)/np.linalg.norm(g0)
    row['gamma_raw_rel']=np.linalg.norm(gd-g0)/np.linalg.norm(g0)
    assert np.max(abs(g))<1.
    d=[]
    for port in range(8):
        for state in range(3):
            ix=a['codes'][:,port]==state
            contact=(g/g0)[:,ix,port]
            assert np.max(abs(contact-contact[:,:1]))<1e-12
            d.append(contact[:,0])
    row['phase_rms_deg']=np.rad2deg(rms(np.angle(d)))
    row['amp_rms_pct']=rms(abs(np.asarray(d))-1.)*100
    if q['tau_rms_deg']:
        assert q['scene']=='shared'
        row['tau_rms_deg']=np.rad2deg(rms(a['estimated_phase'][j]-a['true_shared_phase'][i]))
    if q['arm']=='v8':
        assert np.array_equal(g,gd)
    if q['arm']=='delay8':
        assert np.max(abs(abs(g)-abs(gd)))<1e-12
    if q['scene']=='exact':
        assert np.array_equal(gd,g0)
    if q['scene']=='shared':
        amp=a['true_shared_amp'][i]
        theta=a['true_shared_phase'][i]
        expected=g0*(1+amp[np.arange(8)[None,:],a['codes']])[None,:,:]
        expected*=np.exp(1j*(a['frequency_ghz'][:F,None,None]/3.)*theta[None,None,:])
        assert np.max(abs(expected-gd))<1.e-12
    for key in ('S','prediction','gamma'):
        assert not np.any(a[key][j,F:])
    return row

def main():
    rows=table('b_objects.csv')
    summary=table('b_summary.csv')
    obs=table('b_observations.csv')
    traces=table('b_progress.csv')
    audits=table('b_audit.csv')
    assert len(rows)==504 and len(summary)==84
    assert len(obs)==18 and len({q['object_id'] for q in obs})==6
    assert {int(q['token']) for q in obs}==set(range(18))
    assert len({q['observation_id'] for q in rows})==36
    assert len({q['parent_observation_id'] for q in rows})==6
    assert len({q['key'] for q in traces})==252
    assert len(table('b_geometry.csv'))==36
    a=arrays()
    index={k:j for j,k in enumerate(a['key'])}
    assert len(index)==len(a['key'])==len(audits)
    assert set(index)=={r['key'] for r in rows if r['available']=='True'}
    assert set(index)=={r['key'] for r in audits}
    assert len(index)>=252 and len(index)<=504
    assert np.max(np.linalg.svd(a['S'],compute_uv=False))<1.+1.e-8
    assert np.max(np.abs(a['S']-a['S'].swapaxes(-1,-2)))<1.e-8
    groups={}
    progress={}
    maxdiff=0.
    for t in traces:progress.setdefault(t['key'],[]).append(t)
    for q in rows:
        k=triplet(q)
        block=groups.setdefault(k,{})
        if q['budget']=='work45':
            p=progress[q['key']]
            assert len(p)==int(q['nfev'])<=45
            before=[r for r in p if float(r['elapsed'])<=12*int(q['nfreq'])]
            assert len(before)==int(q['prefix_count'])
            if before:
                best=min(before,key=lambda r:float(r['objective']))
                assert best['best_prefix']=='True'
                assert float(best['elapsed'])==float(q['prefix_time'])
            assert all((r['within_cutoff']=='True')==(r in before) for r in p)
        if q['available']!='True':
            assert q['budget']=='wall' and q['key']=='' and q['prefix_available']=='False'
            continue
        i=int(q['i'])
        assert i not in block
        block[i]=q
        scores=score(q,a,index[q['key']])
        for key,val in scores.items():
            diff=abs(float(q[key])-val)
            assert np.isfinite(diff) and diff<1.e-10,(q['key'],key,val,q[key])
            maxdiff=max(maxdiff,diff)
    assert set(groups)=={triplet(s) for s in summary}
    exact=0
    for g in summary:
        k=triplet(g)
        b=groups[k]
        assert len(b)==int(g['n'])
        if k[0]=='work45':assert len(b)==6
        if not b:continue
        for col in (*METRICS,'inside_rel_l2','bg_rms','volume_ratio','gain','phase_rms_deg','amp_rms_pct'):
            med=float(np.median([float(r[col]) for r in b.values()]))
            maxdiff=max(maxdiff,abs(float(g[col])-med))
        for comp in ('v8','nominal','guard'):
            other=groups[(*k[:3],comp)]
            ii=sorted(b.keys()&other.keys())
            if not ii:continue
            joint=np.ones(len(ii),bool)
            gate=len(ii)==6 and float(g['rel_l2'])<.513
            for col in METRICS:
                x=np.array([float(b[i][col]) for i in ii])
                y=np.array([float(other[i][col]) for i in ii])
                if col in PRIMARY:
                    joint&=x<y
                    gate&=bool(np.median(x)<np.median(y))
                count=np.sum(x<y)
                assert int(g[f'{col}_wins_vs_{comp}'])==count
                maxdiff=max(maxdiff,abs(np.median(x-y)-float(g[f'{col}_delta_vs_{comp}'])))
                if comp=='v8':
                    maxdiff=max(maxdiff,abs(float(g[col+'_efficiency'])-np.sum(y*y)/np.sum(x*x)))
                    if k[-1]=='adaptive':
                        n=int(sum(x!=y))
                        p=min(1.,2*sum(math.comb(n,j) for j in range(min(count,n-count)+1))/2**n)
                        maxdiff=max(maxdiff,abs(float(g[col+'_p_sign'])-p))
            assert int(g[f'all3_vs_{comp}'])==sum(joint)
            assert bool(gate)==(g[f'gate_vs_{comp}']=='True')
            if k[0]=='work45' and k[2]=='exact' and k[-1] in ('guard','adaptive') and comp=='v8':
                for i in ii:
                    for label in ('x','prediction','gamma','h1','h2'):
                        np.testing.assert_array_equal(a[label][index[b[i]['key']]],a[label][index[other[i]['key']]])
                    exact+=1
    assert exact==24
    assert maxdiff<1.e-10,maxdiff
    print(f'B2 verified {len(index)} stored states, {len(rows)} budget rows, {len(summary)} groups, '
          f'{len(traces)} evaluations, {exact} unchanged clean fits. Maximum discrepancy {maxdiff:.3g}.')

if __name__=='__main__':main()
