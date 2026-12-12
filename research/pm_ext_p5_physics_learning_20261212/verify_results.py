"""Recompute the decisive quantities from sealed arrays without the scoring module."""
import csv,json,os
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
E=HERE/'evidence'
OUT=ROOT/'.artifacts'/HERE.name
D=ROOT/'.artifacts'
SRC=Path(os.getenv('PM3D_STORE',D/'port_maxwell_highres_3d_benchmark_20261211'))
def table(path): return list(csv.DictReader(path.open()))
def meta(path): return json.loads(path.read_text())
def rel(x,y): return float(np.sqrt((abs(x-y)**2).sum()/(abs(y)**2).sum()))
def upper(v):
    i,j=np.triu_indices(v.shape[-1])
    return v[...,i,j]
def simulation():
    path=Path(os.getenv('P5_STORE',OUT))
    seal=meta(E/'prediction_seal.json')
    assert seal['complete'] and seal['endpoints']==120 and len(set(seal['files']))==84
    assert all((path/'predictions'/p).exists() for p in seal['files'])
    errors=[]; trial_errors=[]; count=0; fail=0
    scores=table(E/'scores.csv')
    with np.load(path/'rf/reference_plane.npz') as rf:
        for r in scores:
            n,s,a,b=(r[k] for k in ('target','snr','arm','budget'))
            filename=f'{n}_{s}_{a}.npz'
            assert filename in seal['files']
            with np.load(path/'predictions'/filename) as z,np.load(SRC/'vault'/f'{n}.npz') as truth, np.load(SRC/'legal'/f'{n}.npz') as online:
                x=z[b+'_x']; gt=truth['x_fine']
                expanded=np.kron(x,np.ones((2,2,2)))
                proj=gt.reshape(12,2,12,2,12,2).mean(axis=(1,3,5))
                assert np.allclose(proj,truth['x_projected'],atol=1e-13,rtol=0)
                if b=='six':assert np.array_equal(x.ravel(),z['trajectory'][int(r['steps'])])
                gt_mask=gt>=.30; est_mask=expanded>=.30
                metrics={'iou_30':np.logical_and(gt_mask,est_mask).sum()/np.logical_or(gt_mask,est_mask).sum(),
                         'rel_l2':rel(x,proj),'fine_rel_l2':rel(expanded,gt)}
                for g in ('h1','h2'):
                    v=z[b+'_'+g]-truth[g+'_'+s]
                    if g=='h2': v=upper(v)
                    metrics[g+'_sigma']=np.sqrt((abs(v)**2).mean()/2)/float(truth[g+'_sigma_'+s])
                key={'A_raw':'raw','A_cal':'cal','A_noise':'both_noise','A_drift':'drift'}.get(a)
                y=online['coded_'+s] if key is None else rf[f'{n}_{s}_{key}']
                metrics['fit_sigma']=np.sqrt(np.mean(abs(upper(z[b+'_fit']-y))**2)/2)/float(online['coded_sigma_'+s])
                errors.extend(abs(float(r[k])-v) for k,v in metrics.items())
                count+=1
                fail+=int(int(r['steps'])!=6)
                if b=='polish':
                    old=next(q for q in scores if (q['target'],q['snr'],q['arm'],q['budget'])==(n,s,a,'six'))
                    trial_errors.append(float(r['objective'])-float(old['objective']))
    assert count==120 and len(trial_errors)==36 and max(errors)<1e-8 and max(trial_errors)<=1e-9
    return dict(count=count,max_absolute_difference=float(max(errors)),fallback_endpoints=fail,
                refinement_objective_change_max=max(trial_errors))
def real():
    d=OUT/'fresnel'
    assert (d/'all_sealed.json').is_file()
    results=[]
    for r in table(HERE/'fresnel/summary.csv'):
        if r['selection']!='primary':continue
        name=r['target'];arm=r['arm']
        ident={'TwoCubes':'target-01','CubeSpheres':'target-03'}[name]
        p=d/ident/arm
        fit=meta(p/'fit.json'); step=int(r['step'])
        assert fit['accepted'][-1]['step']==step and fit['accepted'][-1]['elapsed_s']<=210
        measured=np.loadtxt(D/'port_maxwell_gpu_fresnel_20261207/raw'/(name+'_TP.exp'))
        m=measured[np.isin(measured[:,3],[7.5,7.75,8.0])]
        with np.load(p/f'held{step:02d}.npz') as z:
            keys=z['keys']; w=z['waveform']
        pred={tuple(k):v for k,v in zip(keys,w)}
        vals=np.array([pred[(round(row[3]*1000),round(row[0])%360,round(row[1]),round(row[2])%360,1)] for row in m])
        assert len(vals)==6561
        diff=abs(rel(vals,m[:,8]+1j*m[:,9])-float(r['out_tp']))
        assert diff<1e-10
        results.append(dict(target=name,arm=arm,n=len(vals),gap=diff))
    assert len(results)==4
    return results
def cavity():
    p=OUT/'cavity'
    assert meta(p/'seal.json')['complete']
    with np.load(p/'predictions.npz') as z,np.load(D/'port_maxwell_highq_parasitic_20261209/closed_modal/sealed.npz') as tr:
        rows=table(HERE/'cavity/scores.csv')
        errors=[]
        for row in rows:
            i=list(z['ids']).index(row['object_id'])
            j=list(z['arms']).index(row['arm'])
            x=z['x'][i,j].ravel()
            errors.append(abs(rel(x,tr['truth'][i].ravel())-float(row['rel_l2'])))
            for g in ['h1','h2']:
                w=z[g][i,j]-tr[g+'_raw'][i]
                if g=='h2':w=upper(w)
                errors.append(abs(np.sqrt(np.mean(abs(w)**2))/.0002-float(row[g+'_noisy_rms_over_sigma'])))
    assert len(rows)==12 and max(errors)<1e-9
    return dict(count=len(rows),max_difference=float(max(errors)))
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('checks',nargs='*')
    checks=ap.parse_args().checks or ['simulation','real','cavity']
    for key in checks:
        t,p=perf_counter(),process_time()
        result={'simulation':simulation,'real':real,'cavity':cavity}[key]()
        record=dict(outputs=result,wall_s=perf_counter()-t,cpu_s=process_time()-p)
        print(key,record)
        (E/f'replay_{key}.json').write_text(json.dumps(record,indent=2)+'\n')
