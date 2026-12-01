"""Independent checks of the sealed physical arrays, rank decisions and interface metrics."""
import argparse
import json
from pathlib import Path

import numpy as np


def relative(a,b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--original-mtimes',action='store_true',
                        help='Check order in the original working directory with unmodified timestamps.')
    args=parser.parse_args()
    run=args.run
    sealed=json.loads((run/'preflight.json').read_text())
    fixed=np.load(run/'review'/'fixed_point_spectra.npz')
    source_noise={}
    rows=[]
    chronology=[]
    validation_errors=[]
    for case in sealed['checks']:
        ident=case['id']
        with np.load(run/'obs'/f'{ident}.npz') as online, np.load(run/'offline'/f'{ident}.npz') as physical, np.load(
                run/'preflight'/f'{ident}.npz') as audit:
            train=np.ix_(physical['rx_train'],physical['tx_train'])
            clean=physical['clean']
            noise=physical['noise']
            assert np.array_equal(online['y'],clean[train]+noise)
            assert np.intersect1d(physical['rx_train'],physical['rx_out']).size==0
            assert np.intersect1d(physical['tx_train'],physical['tx_out']).size==0
            assert clean.shape==(36,18) and online['y'].shape==(24,12)
            assert abs(np.linalg.norm(noise)/np.linalg.norm(clean[train])-.05)<1e-14
            assert max(abs(audit['sigma']-np.linalg.norm(noise)/np.sqrt(2*noise.size)),0)<1e-14
            norm_noise=noise/np.linalg.norm(noise)
            source_noise[case['rows'][0]['shape'],case['rows'][0]['pol']]=norm_noise
            for r in case['rows']:
                n,kind,state=r['n'],r['basis'],r['state']
                stem=f'n{n}_{kind}'
                label=f'{stem}_{state}'
                ref=physical['clean' if r['reference_pitch']==109 else 'clean_check']
                pred=audit[label+'_y_coarse']
                proj=audit[stem+'_y_fine']
                dr=audit[label+'_delta_repr']
                dg=audit[label+'_delta_discrete']
                assert np.array_equal(dr,proj-ref) and np.array_equal(dg,pred-proj)
                closure=np.linalg.norm(pred-ref-dr-dg)/np.linalg.norm(ref)
                assert closure<1e-12
                s=audit[label+'_singular']
                assert len(s)==min(576,r['parameters'])
                assert r['effective_rank']==int(np.sum(s>=1.))
                assert r['numerical_rank']==int(np.sum(s>=s[0]*1e-10))
                assert r['nullity']==r['parameters']-r['numerical_rank']
                assert abs(r['repr_train']-relative(proj[train],ref[train]))<1e-12
                assert abs(r['discrete_train']-np.linalg.norm(dg[train])/np.linalg.norm(ref[train]))<1e-12
                item=dict(shape=r['shape'],pol=r['pol'],n=n,basis=kind,state=state,closure=closure,
                          repr_train=r['repr_train'],coarse_train=r['combined_train'],
                          effective_rank=r['effective_rank'],material_rel=r['material_rel'])
                if state=='pulse':
                    so=fixed[f'{ident}_n{n}_{kind}']
                    item['common_point_erank']=int((so>=1.).sum())
                    item['basis_specific_smax_ratio']=float(s[0]/so[0])
                    if kind=='pulse':
                        item['same_spectrum_replay']=relative(s,so)
                        assert item['same_spectrum_replay']<1e-10
                rows.append(item)
        chronology.append((run/'preflight'/f'{ident}.json').stat().st_mtime_ns)
    for shape in {v[0] for v in source_noise}:
        assert relative(source_noise[shape,'TM'],source_noise[shape,'TE'])<1e-12
    coarse=json.loads((run/'review'/'coarse_true_interface_check.json').read_text())
    ours={(r['shape'],r['pol'],r['state']):r for r in coarse if r['region']=='main'}
    for c in sealed['checks']:
        for r in c['field']:
            other=ours[r['shape'],r['pol'],r['state']]
            for key,alt in [('all_trace_E_relative','E_two_sides_relative'),
                            ('all_trace_D_relative','D_two_sides_relative'),
                            ('all_dn_error_rms_incident','D_normal_two_point_error_rms_incident')]:
                validation_errors.append(abs(other[alt]-r[key]))
    assert max(validation_errors)<1e-9
    online=list((run/'online').glob('*/*.json'))
    first_online=min((p.stat().st_mtime_ns for p in online),default=None)
    sealed_at=(run/'preflight.json').stat().st_mtime_ns
    if args.original_mtimes:
        assert max(chronology)<=sealed_at
        if first_online is not None:
            assert first_online>=sealed_at
    summary=dict(observations=len(sealed['checks']),rows=rows,original_mtimes_checked=args.original_mtimes,
                 max_independent_interface_metric_abs_difference=max(validation_errors),
                 last_case_receipt_mtime_ns=max(chronology),preflight_seal_mtime_ns=sealed_at,
                 first_online_receipt_mtime_ns=first_online)
    (run/'review'/'saved_preflight_checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Validated {len(rows)} rows, {len(sealed["checks"])} observations.')


if __name__=='__main__':
    main()
