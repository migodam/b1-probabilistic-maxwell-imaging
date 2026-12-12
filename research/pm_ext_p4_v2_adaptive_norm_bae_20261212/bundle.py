"""Explicit datasets and scripts only. No credentials, transports, process dumps or unrelated cases."""
from pathlib import Path
import argparse,csv,json,shutil,zipfile
HERE=Path(__file__).resolve().parent
R=HERE.parent;ROOT=R.parent;D=ROOT/'.artifacts';J=D/HERE.name
P=R/'pm_ext_p4_noise_norm_bae_20261212';T=D/P.name
A=R/'port_maxwell_highres_3d_benchmark_20261211'
B=R/'port_maxwell_full_audit_remediation_20261211'
P8=R/'pm_ext_p8_causal_loewner_debye_20261212'
F=R/'port_maxwell_regime3_dispersive_closure_20261209'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def parents():
    items={A/name for name in ('score.py','physics.py','contract.py','stages.py','acquire.py')}
    items.add(R/'port_maxwell_gpu_fresnel_20261207/refine/kernel3.py')
    for folder in [D/A.name,D/A.name/'mps_16x32']:
        for d in ('legal','vault'):items.update((folder/d).glob('*.npz'))
        for method in ['ideal_full_array','pm_one_stage']:
            items.update((folder/'predictions').glob('*_70_'+method+'.npz'))
    items.update(P/f for f in ('a_metric.py','a_prior.py','c_codes/common.py','c_codes/invert.py',
        'c_freq/inverse.py','c_freq/freq_paths.py','results/a_observations.csv'))
    for d,patterns in [('prior',['grid*.npz']),('moments',['*.npz']),('a',['*_BAE.npz','*_scalar.npz'])]:
        for pattern in patterns:items.update((T/d).glob(pattern))
    codes=T/'c_codes'
    items.update([codes/'legal/design.npz',codes/'sealed.json',codes/'offline/labels.json'])
    for d in json.loads((codes/'offline/labels.json').read_text()):
        if (d['k'] in (1,2,4) and d['kind']=='stuck' and d['mode']=='parent') or d['k']==0:
            for folder in ('legal','offline','predictions'):items.add(codes/folder/('%03d.npz'%d['index']))
    items.update(ROOT/r['relative_to_project_root'] for r in read(HERE/'b/b_inputs.csv'))
    items.update([F/'branch_history.py',F/'branch_model.py',R/'port_maxwell_hardware_bench_20261209/simulate.py',
        P8/'a_vf.py',P8/'A_FREEZE_ZH.md',P8/'evidence/repeat_sources.csv'])
    cases=D/B.name/'b_regime3/cases'
    parent=[x.split('|')[1] for x in (P8/'A_FREEZE_ZH.md').read_text().splitlines() if x.startswith('|b11_')]
    assert len(parent)==12
    for name in parent:items.update([cases/name/'matched.npz',cases/name/'raw.npz'])
    for x in read(P8/'evidence/repeat_sources.csv'):
        name=x['id'];items.add(D/P8.name/'repeat/legal'/(name+'.npz'))
        if (cases/name/'matched.npz').is_file():items.update([cases/name/'matched.npz',cases/name/'raw.npz'])
        elif '__p4cf_' in name:
            i=[n for n in parent if n.endswith('__matched_1x')].index(x['parent'])
            items.update([T/f'c_freq/in/{i}.npz',T/f"c_freq/pred/{i}_{int(x['repeat'])+3}.npz"])
        else:items.add(ROOT/x['source'])
    for folder,pat in [('a/scores','*.npz'),('a/extended','*.json'),('repeat/predictions','*.npz'),('repeat/extended','*.json')]:
        items.update((D/P8.name/folder).glob(pat))
    return items
def study(full):
    keep={'.sh','.py','.md','.txt'}
    if full:keep.update({'.svg','.html','.css','.csv','.npz','.json'})
    s={p for p in HERE.rglob('*') if p.suffix in keep and not p.name.startswith('.') and '__pycache__' not in p.parts and p.is_file()}
    return s|{HERE/'b/b_inputs.csv',HERE/'b/b_input_hashes.csv',HERE/'results/parent_a.csv',HERE/'codes/pilot_replay.csv'}
def evidence():
    folders=['four/observed','four/vault','four/packets','four/decisions','four/legal','four/image','fresh/packets','fresh/vault','fresh/image','fresh/decisions','refine','dev','limits','phase_inputs','spectra','a1','image','legal','paths','null_ref','null_y','decisions','single',
        'codes/legal','codes/pilot','codes/offline','codes/pred','b/legal','b/vault','b/fit','b/xinan_complete',
        'b/interrupted','freq/inputs/ab','freq/inputs/c','freq/vault','freq/pred']
    items=set()
    for p in folders:
        items.update(q for q in (J/p).glob('*') if q.is_file() and q.suffix in ('.json','.csv','.npz') and not q.name.startswith('.'))
    items.update(J/q for q in ['codes/sealed.json','freq/closed.json','b/seal.json','b/seal8.json',
        'a1_seal.json','spectra_seal.json','image_a_seal.json','image_c_seal.json','new_null_seal.json','refine_A_seal.json','refine_Z_seal.json','refine_C_seal.json','fresh_seal.json','four_seal.json','budget_seal.json'])
    items.update(q for q in (J/'freq').glob('broad.*') if q.suffix in ('.npz','.json'))
    items.update(J/q for q in ['b/b_engine.json','freq/hardware.json','freq/calibration.log','freq/inference.log'] if (J/q).is_file())
    return items
def project(full):
    files=parents()|study(full)
    if full:files.update(evidence())
    absent=[p for p in files if not p.is_file()]
    if absent:raise FileNotFoundError(absent[:4])
    return sorted(files)
def clone(path,full):
    path=path.resolve()
    if path.exists() and any(path.iterdir()):raise FileExistsError('Select an empty destination')
    files=project(full)
    for item in files:
        dest=path/item.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(item,dest)
    print('staged',len(files),'files in',path)
def package():
    files=project(True);dest=J/'pm-p4-v2-replay-20261212.zip';temp=dest.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as out:
        for p in files:out.write(p,p.relative_to(ROOT),compress_type=zipfile.ZIP_STORED if p.suffix=='.npz' else zipfile.ZIP_DEFLATED)
        out.writestr('START_HERE.txt','See research/'+HERE.name+'/HANDOFF_ZH.md\nRun bash research/'+HERE.name+'/reproduce.sh replay\n')
    temp.replace(dest)
    print('ready',dest,len(files),dest.stat().st_size)
if __name__=='__main__':
    parser=argparse.ArgumentParser();p=parser.add_mutually_exclusive_group(required=True)
    p.add_argument('--stage',type=Path);p.add_argument('--stage-replay',type=Path);p.add_argument('--package',action='store_true')
    args=parser.parse_args()
    if args.package:package()
    else:clone(args.stage or args.stage_replay,bool(args.stage_replay))
