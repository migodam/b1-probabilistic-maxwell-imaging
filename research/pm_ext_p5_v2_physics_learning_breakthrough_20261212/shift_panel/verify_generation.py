"""Check receipt coverage and original-equation residuals. This script does not read vault NPZs."""
import os
for var in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import argparse,csv,json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[2]/'.artifacts'/HERE.parent.name/'shift_panel'


def emit_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def inspect(out,table):
    cfg=json.loads((HERE/'freeze.json').read_text())
    manifest=(HERE/'manifest.txt').read_text().splitlines()
    assert len(set(manifest))==len(manifest)==20
    for key in manifest:
        path=out/key
        assert path.is_file() and not path.is_symlink() and path.stat().st_size>0
    with (HERE/'observations.csv').open() as f:
        rows=list(csv.DictReader(f))
    for axis in range(3):
        assert sorted(d['phase_bins'][axis] for d in cfg['items'])==list(range(6))
    assert len(rows)==12 and len(set(r['observation'] for r in rows))==12
    assert [r['observation'] for r in rows]==sum((m['observations'] for m in cfg['items']),[])
    assert len({d['seed'] for d in cfg['items']})==6
    assert {p.name for p in (out/'legal').glob('*.npz')}=={d['name']+'.npz' for d in cfg['items']}
    samples,states=[],[]
    for i,item in enumerate(cfg['items']):
        name=item['name']
        assert name==f'shift{i:02d}' and item['seed']==261212941+i
        for r,db in zip(rows[2*i:2*i+2],cfg['snr']):
            assert r['material']==name and r['family']==item['family'] and r['group']==cfg['group']
            assert int(r['snr'])==db and int(r['seed'])==item['seed'] and r['role']=='confirmation'
            assert r['path']==f'legal/{name}.npz#coded_{db}' and r['sigma_key']==f'coded_sigma_{db}'
        assert (out/'vault'/(name+'.npz')).is_file()
        # The vault is sealed. Only the forward solver's diagnostic JSON is opened.
        a=json.loads((out/'vault'/(name+'_audit.json')).read_text())
        assert a['target']==name and a['seed']==item['seed'] and a['backend']=='hybrid_mps'
        assert set(a['verified_in_memory'])=={'peer_noise_and_scales','projection','legal_key_set',
                                              'disjoint_masks','per_rhs_original_equation','field_schema'}
        with np.load(out/'legal'/(name+'.npz'),allow_pickle=False) as z:
            assert set(z.files)=={'coded_70','coded_80','coded_sigma_70','coded_sigma_80'}
            for db in cfg['snr']:
                y,sigma=z[f'coded_{db}'],z[f'coded_sigma_{db}']
                assert y.dtype==np.complex128 and y.shape==(4,24,4,4) and np.isfinite(y).all()
                assert sigma.shape==() and sigma>0 and np.isrealobj(sigma)
            assert abs(float(z['coded_sigma_70']/z['coded_sigma_80'])-np.sqrt(10))<1.e-12
        audit=a['true_solver']
        assert [t['frequency'] for t in audit]==cfg['freq_ghz']
        for t in audit:
            r=np.array(t['per_rhs_original_residuals'])
            assert r.shape==(18,) and np.isfinite(r).all()
            assert 0<=r.min() and r.max()==t['max_original_residual']<=cfg['per_rhs_max']
            ledger=t['ledger']
            assert ledger['forward_solve_rhs']>=18
            states.append(dict(material=name,frequency_ghz=t['frequency'],max_original_residual=r.max(),
                rhs=r.size,wall_s=t['wall_s'],cpu_s=t['cpu_s'],setup_s=t['setup_s'],
                green_rhs=int(ledger['green_apply_rhs']),c128_audit_rhs=int(ledger['mps_cpu_c128_audit_rhs']),
                fallback_rhs=int(ledger.get('cpu_fallback_rhs',0)+18*ledger.get('mps_cpu_fallback_calls',0)),
                long_restart=int(ledger.get('strong_calls',0)),impedance_reciprocity=t['impedance_reciprocity'],
                min_hermitian_z=t['main_min_hermitian_z'],max_singular_s16=t['max_singular_S16'],
                **{f'residual_{j:02d}':v for j,v in enumerate(r)}))
        samples.append(dict(material=name,family=item['family'],seed=item['seed'],backend=a['backend'],
                    independent_objects=1,paired_snrs=2,frequencies=len(audit),rhs=18*len(audit),
                    max_original_residual=max(t['max_original_residual'] for t in audit),
                    wall_s=a['seconds'],active_s=a['active_s'],cpu_s=a['cpu_s'],geometry_s=a['geometry_s'],
                    packing_s=a['packing_s'],paced_s=a['paced_s'],pressure_check_wait_s=a['pressure_check_wait_s']))
    runs=[json.loads(f.read_text()) for f in sorted((out/'audit').glob('run_*.json'))]
    assert cfg['time_SGT']<runs[0]['start_SGT']
    assert runs[-1]['complete'] and all(d['nice']==19 and d['threads']==d['fft_workers']==1 for d in runs)
    assert len(states)==30 and sum(t['rhs'] for t in states)==540
    total_wall=sum(r['wall_s'] for r in runs)
    total_cpu=sum(r['cpu_s'] for r in runs)
    summary=dict(complete=True,group=cfg['group'],frozen_SGT=cfg['time_SGT'],independent_materials=len(samples),
        paired_measurements=len(rows),frequency_states=len(states),rhs=sum(t['rhs'] for t in states),
        max_original_residual=max(t['max_original_residual'] for t in states),
        peak_reciprocity=max(t['impedance_reciprocity'] for t in states),
        min_hermitian_z=min(t['min_hermitian_z'] for t in states),
        max_singular_s16=max(t['max_singular_s16'] for t in states),
        c128_audit_rhs=sum(t['c128_audit_rhs'] for t in states),
        fallback_rhs=sum(t['fallback_rhs'] for t in states),
        green_rhs=sum(t['green_rhs'] for t in states),
        long_restart_states=sum(t['long_restart'] for t in states),
        sum_active_s=sum(t['active_s'] for t in samples),worker_wall_s=total_wall,
        worker_cpu_s=total_cpu,average_cpu_cores=total_cpu/total_wall,
        worker_paced_s=sum(r['paced_s'] for r in runs),
        worker_pressure_check_wait_s=sum(r['pressure_check_wait_s'] for r in runs),
        worker_pressure_events=sum(r['pressure_events'] for r in runs),runs=runs,
        scoring='No reconstruction, wave comparison or material scoring in this step')
    table.mkdir(parents=True,exist_ok=True)
    emit_csv(table/'materials.csv',samples)
    emit_csv(table/'states.csv',states)
    (table/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--tables',type=Path,default=HERE)
    a=p.parse_args()
    inspect(a.out,a.tables)
