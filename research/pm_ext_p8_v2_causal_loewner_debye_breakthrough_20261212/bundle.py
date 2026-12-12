"""Stage a minimal replay or start a separate clean rebuild in an empty directory."""
import argparse,shutil,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'.artifacts'/HERE.name
AUDIT='port_maxwell_full_audit_remediation_20261211'
PREV='port_maxwell_highres_3d_benchmark_20261211'
V1='pm_ext_p8_causal_loewner_debye_20261212'
P4='pm_ext_p4_noise_norm_bae_20261212'
PARENTS={
 V1:['a_vf.py','A_FREEZE_ZH.md','evidence/repeat_sources.csv'],
 AUDIT:['b_regime3_run.py','b_regime3_freeze.json'],
 'port_maxwell_regime3_dispersive_closure_20261209':['branch_history.py','branch_model.py','branch_study.py'],
 'port_maxwell_hardware_bench_20261209':['bench.py','calibration.py','circuit_twin.py','simulate.py','touchstone_io.py'],
 PREV:['mps_physics.py','qualify_physics.py','physics.py','contract.py','acquire.py','score.py'],
 'port_maxwell_gpu_fresnel_20261207':['refine/kernel3.py'],
 'port_maxwell_parasitic_ceiling_break_20261209':['network.py','design.py']}
def members(clean=False):
    for folder,names in PARENTS.items():
        for name in names:yield ROOT/'research'/folder/name
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and not any(s.startswith('.') or s=='__pycache__' for s in path.relative_to(HERE).parts):
            if path.name in ('TASK_RESUME.md','REQUEST_ZH.md'):continue
            if clean and path.name not in ('challenge.json','a_fit_dev_nominal.csv','a_fit_dev_phase_shift_outlier.csv') and (path.suffix in ('.png','.pdf','.html','.csv','.json','.npz')):continue
            yield path
    ids=[l.split('|')[1] for l in (ROOT/'research'/V1/'A_FREEZE_ZH.md').read_text().splitlines() if l.startswith('|b11_')]
    assert len(ids)==12
    for name in ids:
        for f in ('raw.npz','matched.npz'):
            yield ROOT/'.artifacts'/AUDIT/'b_regime3'/'cases'/name/f
    yield ROOT/'.artifacts'/PREV/'legal/design.npz'
    old=ROOT/'.artifacts'/V1
    yield old/'b/legal/design.npz'
    for k in range(1,5):
        yield old/'b/vault'/f'd{k}.npz'
        yield old/'b/vault'/f'd{k}_audit.json'
    for j in range(6):yield ROOT/'.artifacts'/P4/f'c_freq/in/{j}.npz'
    for name in ids:
        yield old/'a/scores'/(name+'.npz')
        for ext in ('.npz','.json'):yield old/'a/extended'/(name+ext)
    repeats=sorted((old/'repeat/legal').glob('*.npz'))
    assert len(repeats)==36
    yield from repeats
    if not clean:
        for p in (RUN/'a',RUN/'b'):
            for path in sorted(p.rglob('*')):
                if path.parent == RUN/'a' and path.name in ('replay.log','replay2.log'):continue
                if path.is_file() and path.suffix in ('.json','.jsonl','.npz','.log') and not {'cache','mpl','states'}.intersection(path.parts):
                    yield path

def stage(folder,clean):
    folder=folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):raise ValueError('Choose an empty destination to preserve earlier work')
    for path in members(clean):
        target=folder/path.relative_to(ROOT)
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(path,target)
    for name in ('figures','evidence'):(folder/'research'/HERE.name/name).mkdir(exist_ok=True)
    print(folder)
def bundle():
    output=RUN/'pm-p8-v2-replay-20261212.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in members():z.write(path,path.relative_to(ROOT).as_posix())
        z.writestr('README.md',f'# P8-v2\n\n[研究结论](research/{HERE.name}/REPORT_ZH.md) · [运行说明](research/{HERE.name}/HANDOFF_ZH.md)\n\n请保留隐藏目录 .artifacts。解压根目录内执行\n\n    python3 -m pip install -r research/{HERE.name}/requirements.txt\n    bash research/{HERE.name}/reproduce.sh replay\n')
    print(output,output.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    opt=p.add_mutually_exclusive_group(required=True)
    opt.add_argument('--stage',type=Path)
    opt.add_argument('--clean',type=Path)
    opt.add_argument('--zip',action='store_true')
    args=p.parse_args()
    if args.zip:bundle()
    else:stage(args.clean or args.stage,args.clean is not None)

