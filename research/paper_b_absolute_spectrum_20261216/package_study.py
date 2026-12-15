"""Portable replay, retaining the exact project-relative tree. Optional chunks are plain zip archives."""
from core import *
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
base=ROOT.parents[1];folder=WORK/'release';folder.mkdir(exist_ok=True)
def include(x):
    return x.is_file() and '__pycache__' not in x.parts and not x.name.startswith('.') and x.suffix not in ['.so','.pyc','.dylib']
def write(file,paths):
    with ZipFile(folder/file,'w',allowZip64=True) as z:
        for p in sorted(set(paths)):
            if include(p):z.write(p,p.relative_to(base),compress_type=ZIP_STORED if p.suffix in ['.npz','.pdf'] else ZIP_DEFLATED)
        print(file,len(z.namelist()),flush=True)
    assert (folder/file).stat().st_size<2_000_000_000
def pack():
    files=list(ROOT.rglob('*'))
    files+=list((OLD/'src').rglob('*'))+list((OLD/'locked').rglob('*'))+list((OLD/'em').glob('*.py'))
    files+=[OLD/f for f in ['study.py','spectra.py','certificates.py','plots.py','requirements.txt']]
    files+=list((PREV/'em/mesh').glob('S?_*.npz'))+list((PREV/'em').glob('S?_*.npz'))
    files+=[PREV/'nominal'/f'{n}.npz' for n in ARP]
    for sub in ['fem','enhanced','em','powers','bounds','proofs','plans','metrics','bridge','wall','modes','ritz']:
        files.extend(p for p in (WORK/sub).rglob('*') if 'fields' not in p.parts and 'check_independent' not in p.parts and p.suffix in ('.npz','.npy','.json','.csv'))
    files+=[WORK/'ORIGINAL_REQUEST.txt']
    missing=[p for p in files if not p.exists()]
    assert not missing,missing
    write('paper-b-absolute.zip',files)
def extra():
    groups=[[] for _ in FOUR]
    for source in ['fem','enhanced']:
        for p in sorted((WORK/source/'fields').glob('*.npz')):
            groups[FOUR.index(int(p.stem.split('_')[2])/1000)].append(p)
    for f,paths in zip(FOUR,groups):
        assert len(paths)==114
        write(f'fields-{stamp(f)}.zip',paths)
if __name__=='__main__':
    if 'fields' in sys.argv:extra()
    else:pack()
