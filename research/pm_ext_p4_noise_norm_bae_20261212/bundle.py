"""Inputs for a fresh fit and self-contained archives for PM-P4. No unrelated data."""
import argparse,csv,shutil,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];STUDY=HERE.name
RUN=ROOT/'.artifacts'/STUDY
A=ROOT/'research/port_maxwell_highres_3d_benchmark_20261211'
B=ROOT/'research/port_maxwell_full_audit_remediation_20261211'
D=ROOT/'.artifacts'/A.name
EXT={'.py','.sh','.txt','.md','.html','.svg','.npz','.csv','.json','.css','.js'}
def parents():
    source=[A/k for k in ('contract.py','physics.py','mps_physics.py','score.py','reconstruct.py','stages.py','material_polish.py')]
    source.append(ROOT/'research/port_maxwell_gpu_fresnel_20261207/refine/kernel3.py')
    for p in (D,D/'mps_16x32'):
        source.extend((p/'legal').glob('*.npz'))
        source.extend((p/'vault').glob('*.npz'))
        source.extend((p/'predictions').glob('*_70_ideal_full_array.npz'))
        source.extend((p/'predictions').glob('*_70_pm_one_stage.npz'))
        source.append(p/'sealed_predictions.json')
        sub=A/p.relative_to(D)/'evidence'
        source.extend([sub/'grid_floor.csv',sub/'highres_3d_scores.csv'])
    source.extend(ROOT/r['relative_to_project_root'] for r in csv.DictReader((HERE/'b/b_inputs.csv').open()))
    source.extend(B/name for name in ('b_regime3_run.py','b_regime3_freeze.json','evidence/b_independent_objects.csv'))
    source.extend(B.parent/'port_maxwell_regime3_dispersive_closure_20261209'/name for name in
                 ('branch_history.py','branch_model.py','branch_study.py','requirements.txt'))
    source.append(B.parent/'port_maxwell_hardware_bench_20261209/simulate.py')
    f=ROOT/'.artifacts'/B.name/'b_regime3/cases'
    for parent in sorted(f.glob('b11_n*__matched_1x')):
        if parent.name.split('__')[0].split('_')[-1] in ('notch','pass','unequal'):
            source.extend([parent/'raw.npz',parent/'matched.npz'])
    return set(source)
def evidence():
    files=[]
    for key,pattern in (
      ('prior','grid*.npz'),('moments','*'),('a','*'),('counter','*.npz'),('cuda','audit*.npz'),
      ('b','*.npz'),('b','*.json'),('b','*.csv'),('b','*.log'),
      ('c_codes/legal','*.npz'),('c_codes/offline','*'),('c_codes/predictions','*.npz'),
      ('c_codes','*.json'),('c_codes','*.log'),
      ('c_freq/stability','*'),('c_freq/in','*.npz'),('c_freq/vault','*'),('c_freq/pred','*.npz'),
      ('c_freq','*.json'),('c_freq','*.log'),('','a*.log'),('','online12.log'),('','offline.log'),('','cuda*.log')):
        files.extend(x for x in (RUN/key).glob(pattern) if x.is_file() and x.suffix in {'.log','.json','.csv','.npz'})
    for key in ('a/seal.json','b/b_seal.json','c_codes/sealed.json','c_freq/closed.json','cuda/audit16.npz','cuda/audit12.npz'):
        assert RUN/key in files,key
    return set(files)
def studies(minimal=False):
    keep={'.py','.sh','.txt'} if minimal else EXT
    files={x for x in HERE.rglob('*') if x.is_file() and x.suffix in keep and not x.name.startswith('.') and '__pycache__' not in x.parts}
    files.add(HERE/'b/b_inputs.csv')
    if minimal:files.add(HERE/'HANDOFF_ZH.md')
    return files
def clone(folder,full):
    folder=folder.resolve()
    if folder.exists() and any(folder.iterdir()):raise FileExistsError('Use an empty destination for the staged project.')
    fs=parents() | studies(minimal=not full)
    if full:fs.update(evidence())
    for x in sorted(fs):
        loc=folder/x.relative_to(ROOT);loc.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(x,loc)
    print('Staged',len(fs),'inputs, scripts and requested outputs in',folder)
def package():
    items=parents()|studies()|evidence()
    path=RUN/'pm-p4-replay-20261212.zip'
    temp=path.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for x in sorted(items):
            z.write(x,arcname=x.relative_to(ROOT),compress_type=zipfile.ZIP_STORED if x.suffix=='.npz' else zipfile.ZIP_DEFLATED)
        z.writestr('START_HERE.txt','See research/'+STUDY+'/HANDOFF_ZH.md\nRun bash research/'+STUDY+'/reproduce.sh replay\n')
    temp.replace(path)
    print(path,len(items),path.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    q=p.add_mutually_exclusive_group(required=True)
    q.add_argument('--stage',type=Path,help='copy the fixed inputs and code to a new project root')
    q.add_argument('--stage-replay',type=Path,help='also include the score vaults and results from this study')
    q.add_argument('--package',action='store_true')
    args=p.parse_args()
    if args.package:package()
    else:clone(args.stage or args.stage_replay,args.stage_replay is not None)
