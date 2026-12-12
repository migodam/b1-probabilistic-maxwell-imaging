"""Only explicit deployment inputs. The confirmation geometry, train pairs and scorers stay offline."""
import sys,zipfile,io,re,json,argparse,os
from pathlib import Path
import numpy as np
Z=Path(__file__).resolve().parent
U=Z.parent
ROOT=U.parents[1]
H=U.parent/'port_maxwell_highres_3d_benchmark_20261211'
P=U.parent/'pm_ext_p5_physics_learning_20261212'
F=U.parent/'port_maxwell_gpu_fresnel_20261207'
L=U.parent/'port_maxwell_parasitic_ceiling_break_20261209'
J=ROOT/'.artifacts'/U.name
K=J/Z.name
S=J.parent/H.name
def add(z,p,keys):
    file=io.BytesIO()
    with np.load(p,allow_pickle=False) as f:np.savez_compressed(file,**{k:f[k] for k in keys})
    z.writestr(p.relative_to(ROOT).as_posix(),file.getvalue())
def send(z,group,name,**kw):
    f=io.BytesIO();np.savez_compressed(f,**kw)
    z.writestr((K/'inputs'/group/(name+'.npz')).relative_to(ROOT).as_posix(),f.getvalue())
def make(path,group):
    if group=='hardware':group='fit'
    if group=='learn':
        from pairs import training_only
        return training_only(path)
    files=[U/k for k in ['inversion.py','lm.py','lift.py','krylov.py','gpu.py','sensitivity.py','ports.py','prior.py',
                'cell/neural.py','cell/__init__.py','phase_prior/guide.py','phase_prior/__init__.py','evidence/policy.json',
                'refinement/prefix.py','refinement/solver.py','native/physical.py','denoise/anchor.py','localfield/execute.py','localfield/active.py','localfield/fixture_bank.py','localfield/fast.py','localfield/online.py','visible_prior/__init__.py','visible_prior/model.py']]
    files.extend([H/'contract.py',H/'physics.py',P/'rf.py',F/'refine/kernel3.py',L/'design.py',L/'network.py',
       J/'models/final200/current.pt',J/'cell/model.npz',J/'visible_prior/physics.pt'])
    files.extend([Z/'execute.py',Z/'trace_input.py',Z/'resolution.py'])
    if group!='fit':
        files.extend([Z/'reconstruct8.py',Z/'innovation.py',Z/'risk.py',K/'learn/full.pt',K/'learn/blind.pt'])
    if group not in ('dev','fit'):files.append(Z/'evidence/lock.json')
    if group in ('old','moment'):files.extend([U/'trajectory/innovation.py',J/'trajectory/learn/full.pt'])
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in files:
            inp=f
            z.write(inp,f.relative_to(ROOT))
        add(z,S/'legal/design.npz',['frequency_ghz','hold_frequency_ghz','gamma','background_s','n','n_truth'])
        if group=='fit':
            for i in range(200):
                with np.load(J/f'data/train/{i:04}.npz') as d:
                    send(z,group,f'fit{i:03}',y=d['y'],sigma=d['sigma'])
        elif group=='dev':
            for i in range(15):
                with np.load(J/f'data/val/{i:04}.npz') as d:
                    send(z,group,f'val{i:02}',y=d['y'],sigma=d['sigma'])
        elif group=='stress':
            for i in range(5):
                with np.load(J/f'data/ood/{i:04}.npz') as d:send(z,group,f'ood{i:04}_70',y=d['y'],sigma=d['sigma'])
        else:
            src={'old':S,'new':J/'confirmation','offset':J/'offset_panel','seam':J/'seam_panel','moment':J/'moment_panel'}[group]
            paths=sorted(p for p in (src/'legal').glob('*.npz') if p.stem!='design')
            assert len(paths)==6
            for p in paths:
                with np.load(p) as d:
                    for db in (70,80):send(z,group,f'{p.stem}_{db}',y=d[f'coded_{db}'],sigma=d[f'coded_sigma_{db}'])
        assert all(not any(bad in k for bad in ('vault','score','predictions','observations','private','/geometry.py','synthesize.py','/train/','/panel/')) for k in z.namelist())
    print('prepared',group,path.stat().st_size,flush=True)
def receive(path,group):
    dst=K/(group if group in ('dev','fit','learn','hardware') else 'results/'+group)
    dst.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            pattern=r'val\d\d_b[012]\.(npz|json)' if group=='dev' else group+r'\d\d_(70|80)_[A-Z]+\.(npz|json)'
            if group in ('fit','hardware'):pattern=r'fit[0-9]{3}\.(npz|json)'
            if group=='learn':pattern=r'((full|blind)\.pt|loss.csv|training.json)'
            assert re.fullmatch(pattern,n)
            p=dst/n
            if p.is_file():
                assert p.read_bytes()==z.read(n),f'conflicting earlier record for {n}'
                continue
            part=p.with_suffix('.part')
            part.write_bytes(z.read(n));part.replace(p)
    print('received',group,len(z.namelist()),flush=True)
if __name__=='__main__':
    act,g,path=sys.argv[1:]
    assert g in ('dev','old','new','stress','offset','seam','moment','fit','learn','hardware') and act in ('make','receive')
    (make if act=='make' else receive)(Path(path),g)
