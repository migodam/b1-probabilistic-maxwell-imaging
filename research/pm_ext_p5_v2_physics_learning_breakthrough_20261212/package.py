"""Numerical replay archive. A closed list of derived arrays, synthetic measurements and logs."""
from pathlib import Path
import json,zipfile
U=Path(__file__).resolve().parent
ROOT=U.parents[1]
ART=ROOT/'.artifacts'
J=ART/U.name
H=ART/'port_maxwell_highres_3d_benchmark_20261211'
P=ART/'pm_ext_p5_physics_learning_20261212'
C=ART/'port_maxwell_highq_parasitic_20261209/closed_modal'
def build():
    seal=json.loads((U/'evidence/prediction_seal.json').read_text())
    assert seal['complete'] and seal['count']==240
    assert len(json.loads((J/'fresnel/all_sealed.json').read_text())['entries'])==4
    assert json.loads((J/'cavity/seal.json').read_text())['complete']
    assert json.loads((U/'data/summary.json').read_text())['complete']
    names=set()
    def take(folder,*keys):
        for key in keys:
            paths=[p for p in folder.glob(key) if p.is_file() and not p.name.startswith('.')]
            assert paths,(folder,key)
            names.update(paths)
    for group in ['train','val','ood']:
        take(J/'data',group+'/*.npz','audit/'+group+'/*.json')
    take(J/'data','audit/run_*.json')
    for name in ['pilot20','mid50','final200']:
        take(J/'models'/name,'clock.json','current.pt','training.csv','validation.csv')
    take(J/'panel','*.npz','*.json')
    take(J/'hardware_mps','*.npz','*.json')
    take(J/'hardware_cuda','*.npz','*.json')
    for group in ['val/dev'+str(k) for k in range(1,6)]+['ood/pressure']:
        take(J/group,'*.npz','*.json','summary.csv')
    take(J/'temp','bps.json','bps.npz','lm0.py','lm_pre_accel.py','pilot0.py',
         'pilot2.log','white2.log','checks20.json')
    take(J/'cavity','*.npz','*.json','implicit_frozen.py')
    take(J/'fresnel','all_sealed.json','device.json','run.log','protocol_as_run.md')
    for obj in ['target-01','target-03']:
        for arm in ['B','C']:
            take(J/'fresnel'/obj/arm,'coarse.npz','fit.json','fit.npz','step*.npz','sealed.json','held*.npz')
    take(J/'fresnel/load_diagnostic/target-01/C','coarse.npz','fit.json','fit.npz','step*.npz')
    take(P,'training/032.npz')
    take(H,'legal/design.npz')
    for n in ('four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell'):
        take(H,'legal/'+n+'.npz','vault/'+n+'.npz')
        for db in (70,80):
            for method in ['pm_one_stage','vvna_passive_cov']:
                take(H/'predictions',f'{n}_{db}_{method}.npz')
    take(C,'contract.json','legal.npz','sealed.npz')
    dest=J/'pm-p5-v2-physics-learning-20261212-replay.zip'
    tmp=dest.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
        for path in sorted(names):
            assert not path.is_symlink() and not set(path.parts)&{'cloud','raw','online_verified'}
            assert 'private' not in path.name.lower() and path.suffix not in ['.exp','.key']
            archive.write(path,path.relative_to(ROOT).as_posix())
    tmp.replace(dest)
    print(dest,len(names),dest.stat().st_size)
if __name__=='__main__':build()
