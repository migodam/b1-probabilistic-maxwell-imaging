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
def prepare(group):
    assert group in ('old','new','stress')
    dest=K/'inputs'/group
    dest.mkdir(parents=True,exist_ok=True)
    if group=='stress':
        for i in range(5):
            with np.load(J/'data/ood'/f'{i:04d}.npz') as d:
                assert int(d['snr'])==70
                p=dest/f'ood{i:04d}_70.npz'
                np.savez_compressed(p,y=d['y'],sigma=d['sigma'])
                yield p
    else:
        src=S if group=='old' else J/'confirmation'
        paths=sorted(p for p in (src/'legal').glob('*.npz') if p.stem!='design')
        assert len(paths)==6
        for p in paths:
            with np.load(p) as f:
                for db in (70,80):
                    q=dest/f'{p.stem}_{db}.npz'
                    np.savez_compressed(q,y=f[f'coded_{db}'],sigma=f[f'coded_sigma_{db}'])
                    yield q
def make(path,group):
    run=group!='dev'
    pieces=[U/k for k in ['inversion.py','lm.py','lift.py','krylov.py','gpu.py','sensitivity.py','ports.py','prior.py',
                         'cell/neural.py','cell/__init__.py','evidence/policy.json']]
    pieces.extend([Z/k for k in ['prefix.py','solver.py','execute.py','measure.py' if run else 'develop.py']])
    pieces.extend([H/'contract.py',H/'physics.py',P/'rf.py',F/'refine/kernel3.py',L/'design.py',L/'network.py',
       J/'models/final200/current.pt',J/'cell/model.npz'])
    if run:pieces.append(Z/'evidence/decision.json')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in pieces:z.write(f,f.relative_to(ROOT))
        add(z,S/'legal/design.npz',['frequency_ghz','hold_frequency_ghz','gamma','background_s','n','n_truth'])
        if group=='dev':
            for i in (1,3,5,7,9,0,2):
                add(z,J/f'data/val/{i:04d}.npz',['y','sigma','snr'])
        else:
            for p in prepare(group):z.write(p,p.relative_to(ROOT))
        assert all(not any(bad in k for bad in ('vault','score','predictions','observations','private','geometry.py','synthesize.py','/train/','/panel/')) for k in z.namelist())
    print('prepared',group,path.stat().st_size)
def receive(src,group):
    dest=K/'dev' if group=='dev' else K/'results'/group
    with zipfile.ZipFile(src) as z:
        for f in z.infolist():
            p=Path(f.filename)
            if group=='dev':
                assert len(p.parts)==2 and re.fullmatch(r'prefix|m\d{3}_(scaled|fixed)_\d+',p.parent.name)
                assert re.fullmatch(r'\d{4}\.(json|npz)',p.name)
            else:
                assert len(p.parts)==1 and re.fullmatch(r'[a-z0-9_]+_(70|80)_(RAW|CAL|P|C|A|L)\.(json|npz)',p.name)
            if group=='dev':
                record=json.loads(z.read(p.with_suffix('.json').as_posix()))
                dev=record['backend'] if p.parent.name=='prefix' else record['machine']['backend']
                assert dev in ('cpu','cuda','mps')
                final=(dest/dev/p) if dev!='mps' else (dest/p)
            else:
                final=dest/p
            if final.is_file():continue
            final.parent.mkdir(parents=True,exist_ok=True)
            tmp=final.with_suffix('.receiving')
            tmp.write_bytes(z.read(f))
            tmp.replace(final)
        print('received',group,len(z.namelist()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('make','receive'))
    p.add_argument('group',choices=('old','new','stress','dev'))
    p.add_argument('path',type=Path)
    a=p.parse_args()
    (make if a.action=='make' else receive)(a.path,a.group)
