"""Prepare the B1 replay bundle from retained sources and measured inputs. No cache or user files."""
from base import *
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
from itertools import product
import contract as c
DEST=O/'pm-p3-v2-siegel-20261212-replay.zip'
def ordinary(p):
    return p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and not p.name.startswith('.') and p.suffix!='.pyc'
def sources():
    for p in D.rglob('*'):
        if ordinary(p):yield p
    for f in ('contract','stages'):yield D.parent/HI/(f+'.py')
    for f in ('design','network','forward'):yield D.parent/'port_maxwell_parasitic_ceiling_break_20261209'/(f+'.py')
    for f in ('pilot_vec_cavity','pilot_yee'):yield D.parent/'port_maxwell_vector_20261206'/(f+'.py')
    yield D.parent/Q/'geometry.py'
    yield D.parent/P/'calibration/results.csv'
def results():
    for sub in ['calibration','edge','blind','transfer']:
        for p in (O/sub).rglob('*'):
            if not ordinary(p) or 'cache' in p.parts or 'features' in p.parts:continue
            if p.suffix=='.log' and sub!='calibration':continue
            if p.name=='nist-meta.json':continue
            yield p
    for s in ('test.log','test2.log','solver0a.log','solver0b.log','solver1a.log','solver1b.log'):
        yield O/s
    for s in ('legal.npz','sealed.npz','contract.json'):
        yield Q1/'closed_modal'/s
    yield H/'legal/design.npz'
    for t in c.TARGETS:
        for k in ['legal','vault']:yield H/k/(t+'.npz')
        for db in (65,70,80):
            yield H/'stage1'/f'{t}_{db}_passive.npz'
            yield H/'predictions'/f'{t}_{db}_pm_one_stage.npz'
            for folder in ('pilot','pilot_siegel','network'):
                yield P1/folder/f'{t}_{db}.npz'
            for arm in ('cayley','siegel'):
                yield P1/'choice'/f'{arm}_{t}_{db}.npz'
    for p in (P1/'calibration/inputs').glob('array_n64_f*.npz'):yield p
def collect():
    return sorted(set(sources())|set(results()))
if __name__=='__main__':
    entries=collect()
    if 'list' in sys.argv:
        print(len(entries),sum(p.stat().st_size for p in entries))
    else:
        with ZipFile(DEST,'w',compression=ZIP_DEFLATED,compresslevel=4) as out:
            for p in entries:
                assert ordinary(p),p
                out.write(p,p.relative_to(R),ZIP_STORED if p.suffix in ['.npz','.zip','.pdf'] else ZIP_DEFLATED)
        print(DEST.name,len(entries),round(DEST.stat().st_size/2**20,2),'MiB')
