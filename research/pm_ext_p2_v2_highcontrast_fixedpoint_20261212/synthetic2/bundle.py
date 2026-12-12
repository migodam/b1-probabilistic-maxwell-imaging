"""Construct a training-only package with opaque identities and legal observations."""
import tarfile,sys,hashlib,json,io
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/'.artifacts'/HERE.parent.name/'synthetic2'
LEGAL=ART.parent/'acquisition'/'legal'
TRAIN=ART/'train'
SRC=ROOT/'research'
SEED=121220268
def dig(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--tag',required=True)
    a=p.parse_args()
    cases=[f'{k}_e{e:02d}' for k in ('shell','hollow','gap') for e in (6,9,12)]
    if a.dev:cases=['shell_e09','hollow_e09']
    np.random.default_rng(SEED).shuffle(cases)
    TRAIN.mkdir(exist_ok=True,parents=True)
    destination=ART/(a.tag+'.tgz')
    sub=TRAIN/a.tag
    sub.mkdir(exist_ok=True)
    files=[]
    for k,names in {
        'port_maxwell_highres_3d_benchmark_20261211':'physics.py contract.py stages.py',
        'port_maxwell_parasitic_ceiling_break_20261209':'design.py network.py',
        'port_maxwell_gpu_fresnel_20261207/refine':'kernel3.py cie3d.py',
        HERE.parent.name+'/synthetic':'vie.py search.py shapes.py block.py projected.py split.py held_audit.py',
    }.items():
        files.extend(SRC/k/n for n in names.split())
    for f in 'grid.py geometry.py fit.py wave.py runner.py assurance.py'.split():
        if (HERE/f).exists():files.append(HERE/f)
    for f in ('DEV_FREEZE_ZH.md','FREEZE_ZH.md'):
        if (HERE/f).exists():files.append(HERE/f)
    with np.load(LEGAL/'design.npz') as x:np.savez(sub/'design.npz',gamma=x['gamma'],background_s=x['background_s'])
    files.append(sub/'design.npz')
    ids={}
    for i,c in enumerate(cases):
        uri=LEGAL/(c+'.npz')
        f=sub/(f'u{i+1:02d}.npz')
        with np.load(uri) as x:np.savez(f,coded_70=x['coded_70'],coded_sigma_70=x['coded_sigma_70'])
        ids[f.stem]=dict(target=c,original_sha256=dig(uri),anonymous_sha256=dig(f))
        files.append(f)
    with tarfile.open(destination,'w:gz') as z:
        for f in files:z.add(f,arcname=f.relative_to(ROOT))
    mapping=dict(inputs=ids,files={str(f.relative_to(ROOT)):dig(f) for f in files},archive=dig(destination))
    (ART/(a.tag+'_mapping.json')).write_text(json.dumps(mapping,indent=2))
    print(destination,dig(destination),len(cases))
if __name__=='__main__':build()
