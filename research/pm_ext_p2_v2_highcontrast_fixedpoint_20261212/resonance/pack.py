"""Prepare a dedicated CPU work area, never include unrelated experiment files."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import argparse,sys
D=Path(__file__).resolve().parent
project=D.parents[2]
A=project/'.artifacts'/D.parent.name
root=A/D.name
root.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser()
p.add_argument('--kind',choices=['source','legacy','acquire'],default='source')
kind=p.parse_args().kind
with ZipFile(root/(kind+'.zip'),'w',ZIP_DEFLATED,compresslevel=1) as z:
    for f in list(D.glob('*.py'))+list((D.parent/'cavity').glob('*.py')):
        z.write(f,f.relative_to(project))
    if kind=='legacy':
        for name,case in zip(['t03','t08','t05'],['shell','hollow','gap']):
            f=A/'cavity/depth/n32_k114/legal'/(case+'_e09.npz')
            z.write(f,(root/'fixed/legal'/(name+'.npz')).relative_to(project))
    if kind=='acquire':
        for folder in ('24/vault','32/vault','depth/n32_k114/legal','depth/n32_k114/offline'):
            for f in (A/'cavity'/folder).glob('*_e??.npz'):z.write(f,f.relative_to(project))
