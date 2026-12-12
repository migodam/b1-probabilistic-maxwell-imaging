"""Audit independent stream structure and generation costs. No benchmark sample access."""
import argparse, csv, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from generate import COUNTS, FAMILIES, FREQUENCIES, BASE, HERE, ART, stream, acquisition_times


def inspect(out, receipts, partial=False):
    start=time.perf_counter()
    keys={'x24','x12','family','snr','seed','sigma','y'}
    entries=[]
    expanded=[]
    seen=set()
    seq=list(stream())
    assert len(seq)==len(set(seq))==sum(COUNTS.values())
    for block,(split,i) in enumerate(seq):
        name=f'{split}/{i:04d}'
        packet=out/(name+'.npz')
        if not packet.exists() and partial:
            continue
        d=json.loads((out/'audit'/(name+'.json')).read_text())
        with np.load(packet,allow_pickle=False) as z:
            assert set(z.files)==(keys if split=='train' else keys|{'h1','h2'})
            seed=int(z['seed'])
            assert seed==BASE[split]+i==d['seed'] and seed not in seen
            seen.add(seed)
            family=str(z['family'])
            assert family==FAMILIES[i%5]==d['family']
            snr=int(z['snr'])
            sigma=float(z['sigma'])
            assert snr==d['snr'] and sigma==float(acquisition_times(snr)['coded']['thermal_sigma'])
            assert snr==(70 if split=='ood' else (70,80)[i%2])
            x=z['x24']
            v=z['x12']
            assert x.shape==(24,)*3 and v.shape==(12,)*3
            assert np.min(x)>=0 and 0<np.max(x)<=(8. if split=='ood' else 5.5)+1e-12
            assert np.max(x)==d['max_x24']
            proj=x.reshape(12,2,12,2,12,2).mean(axis=(1,3,5))
            proj_err=np.max(np.abs(v-proj))
            assert proj_err<1e-12
            for key,shape in (('y',(4,24,4,4)),('h1',(4,24,2,4)),('h2',(24,4,4))):
                if key not in z.files:
                    continue
                a=z[key]
                assert np.iscomplexobj(a) and a.shape==shape and np.isfinite(a).all()
                if key!='h1':
                    assert np.array_equal(a,a.swapaxes(-1,-2))
        fg=d['frequencies']
        assert tuple(r['freq'] for r in fg)==FREQUENCIES[:4 if split=='train' else 5]
        assert d['item']==name
        assert d['max_residual']==max(r['max_original_residual'] for r in fg)
        for r in fg:
            ledger=r['ledger']
            res=np.asarray(r['per_rhs_original_residuals'])
            assert res.shape==(18,) and np.isfinite(res).all()
            assert 0<=res.min() and 0<res.max()==r['max_original_residual']<=1e-5
            expanded.append(dict(id=name,split=split,device=d['device'],family=family,freq=r['freq'],
                max_residual=res.max(),rhs=len(res),setup_s=r['setup_s'],wall_s=r['total_s'],
                max_singular_s=r['main_spectral_norm_s'],min_hermitian_z=r['main_min_hermitian_z'],
                reciprocity=r['impedance_reciprocity'],
                green_rhs=ledger.get('green_apply_rhs',0)+ledger.get('cuda_rhs',0),
                fp64_rhs=ledger.get('audit_c128_rhs',0)+ledger.get('mps_cpu_c128_audit_rhs',0),
                fallback_rhs=ledger.get('cpu_fallback_rhs',0)+18*ledger.get('mps_cpu_fallback_calls',0),
                support_branch=ledger.get('strong_calls',0),
                longest_restart=max([0]+[int(k.split('_')[2]) for k,v in ledger.items()
                                          if k.startswith('support_restart_') and v])))
        entries.append(dict(id=name,stream=block,split=split,seed=seed,family=family,snr=snr,
                    sigma=sigma,device=d['device'],freqs=len(fg),nominal_peak=d['nominal_peak_contrast'],
                    max_x24=x.max(),max_x12=v.max(),max_projection_error=proj_err,
                    fraction_positive=float((x>0).mean()),fraction_active_030=float((x>=.3).mean()),
                    volume_l2=float(np.linalg.norm(x)/np.sqrt(x.size)),
                    max_residual=d['max_residual'],geometry_s=d['geom_s'],wall_s=d['wall_s'],
                    cpu_s=d['cpu_s']))
    if not partial:
        assert len(entries)==230 and len(expanded)==950
        for split,n in COUNTS.items():
            assert {p.name for p in (out/split).glob('*.npz')}=={f'{i:04d}.npz' for i in range(n)}
            assert {p.name for p in (out/'audit'/split).glob('*.json')}=={f'{i:04d}.json' for i in range(n)}
    stats={}
    for key in COUNTS:
        group=[r for r in entries if r['split']==key]
        costs=[r for r in expanded if r['split']==key]
        if not group:
            continue
        stats[key]=dict(n=len(group),frequencies=len(costs),by_device=dict(Counter(r['device'] for r in group)),
            by_family=dict(Counter(r['family'] for r in group)),by_snr=dict(Counter(r['snr'] for r in group)),
            min_nominal_peak=min(r['nominal_peak'] for r in group),
            max_nominal_peak=max(r['nominal_peak'] for r in group),
            min_peak24=min(r['max_x24'] for r in group),max_peak24=max(r['max_x24'] for r in group),
            max_residual=max(r['max_residual'] for r in group),sum_wall_s=sum(r['wall_s'] for r in group),
            sum_cpu_s=sum(r['cpu_s'] for r in group),
            sum_geometry_s=sum(r['geometry_s'] for r in group),
            sum_setup_s=sum(r['setup_s'] for r in costs),
            full_rhs=sum(r['rhs'] for r in costs),green_rhs=sum(r['green_rhs'] for r in costs),
            fp64_rhs=sum(r['fp64_rhs'] for r in costs),fallback_rhs=sum(r['fallback_rhs'] for r in costs))
        if not partial:
            assert stats[key]['by_family']=={f:COUNTS[key]//len(FAMILIES) for f in FAMILIES}
        stats[key]['cost_by_device']={}
        for device in sorted(stats[key]['by_device']):
            subset=[r for r in group if r['device']==device]
            states=[r for r in costs if r['device']==device]
            time_s=[r['wall_s'] for r in subset]
            stats[key]['cost_by_device'][device]=dict(
                n=len(subset), frequencies=len(states), full_rhs=sum(r['rhs'] for r in states),
                sum_wall_s=sum(time_s), median_wall_s=float(np.median(time_s)),
                max_wall_s=max(time_s),slowest_item=subset[int(np.argmax(time_s))]['id'],
                sum_cpu_s=sum(r['cpu_s'] for r in subset),
                max_residual=max(r['max_residual'] for r in states),
                fp64_rhs=sum(r['fp64_rhs'] for r in states),
                fallback_rhs=sum(r['fallback_rhs'] for r in states))
    runs=[json.loads(p.read_text()) for p in sorted((out/'audit').glob('run_*.json'))]
    summary=dict(n=len(entries),complete=len(entries)==230,unique_seeds=len(seen),frequency_rows=len(expanded),
                 max_singular_s=max(r['max_singular_s'] for r in expanded),
                 min_hermitian_z=min(r['min_hermitian_z'] for r in expanded),
                 peak_reciprocity_error=max(r['reciprocity'] for r in expanded),
                 max_projection_error=max(r['max_projection_error'] for r in entries),groups=stats,
                 runs=runs,audit_wall_s=time.perf_counter()-start,
                 sum_run_wall_s=sum(float(r.get('wall_s',0)) for r in runs),
                 sum_cpu_samples_s=sum(r['cpu_s'] for r in entries),
                 sum_sample_wall_s=sum(r['wall_s'] for r in entries),
                 sum_pacing_s=sum(float(r.get('pacing_s',0)) for r in runs),
                 sum_pressure_wait_s=sum(float(r.get('pressure_wait_s',0)) for r in runs),
                 support_branch_frequencies=sum(bool(v['support_branch']) for v in expanded),
                 support_branch_fallback_rhs=sum(v['fallback_rhs'] for v in expanded if v['support_branch']))
    if not partial:
        receipts.mkdir(parents=True,exist_ok=True)
        for rows,name in ((entries,'materials.csv'),(expanded,'states.csv')):
            with (receipts/name).open('w',newline='') as dest:
                w=csv.DictWriter(dest,fieldnames=list(rows[0]),lineterminator='\n')
                w.writeheader()
                w.writerows(rows)
        (receipts/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ART/HERE.parent.name/'data')
    p.add_argument('--receipts',type=Path,default=HERE)
    p.add_argument('--partial',action='store_true',help='read-only, allow incomplete streams')
    a=p.parse_args()
    print(json.dumps(inspect(a.out,a.receipts,a.partial),indent=2,allow_nan=False))
