"""Derived synthetic data, numerical results and declared replay logs only."""
from pathlib import Path
import json,csv,zipfile
Z=Path(__file__).resolve().parent
U=Z.parent
ROOT=U.parents[1]
J=ROOT/'.artifacts'/U.name
K=J/Z.name
def pack():
    files=set()
    def include(folder,*patterns):
        for pat in patterns:
            paths=[p for p in folder.glob(pat) if p.is_file() and not p.name.startswith('.')]
            assert paths,(folder,pat)
            files.update(paths)
    seal=json.loads((Z/'evidence/seal.json').read_text())
    assert seal['complete'] and seal['jobs']==125 and seal['forecasts']==375
    for entry in seal['files']:
        p=K/entry
        assert p.is_file() and p.with_suffix('.json').is_file()
        files.update([p,p.with_suffix('.json')])
    for group in ['','cpu','cuda']:
        include(K/'dev'/group,'prefix/*.npz','prefix/*.json','m*/*.npz','m*/*.json')
    include(K/'logs','*.log')
    include(J/'cell','model.npz','candidate_*.npz','waves/*.npz','waves/*.json','cpu_probe/0000_slope.npz',
            'train.log','waves.log','score.log','ablation.log','check.log','diagnostic.log')
    include(J/'confirmation','legal/conf*.npz','vault/conf*.npz','vault/conf*_audit.json','audit/run_*.json','synthesis.log')
    with (U/'cavity_refine/PACKAGE_FILES.csv').open() as f:
        for row in csv.DictReader(f):
            if row['role']=='evidence':
                p=ROOT/row['path']
                assert p.is_relative_to(J/'cavity_refine')
                files.add(p)
    with (U/'fresnel_strict/manifest.txt').open() as f:
        for row in f:
            if not row.strip():continue
            p=J/'fresnel_strict'/row.strip()
            assert p.exists() and p.is_relative_to(J/'fresnel_strict')
            files.add(p)
    out=K/'pm-p5-v2-subcells-20261212-replay.zip'
    tmp=out.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in sorted(files):
            key=p.relative_to(ROOT)
            assert not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(J.resolve())
            assert not {'private','control','cloud','raw','online','inputs','..'}&set(key.parts)
            assert 'private' not in p.name and p.suffix in ('.npz','.json','.csv','.log','.txt','.md','.py')
            z.write(p,key.as_posix())
    tmp.replace(out)
    print('numerical replay',out,len(files),out.stat().st_size)
if __name__=='__main__':pack()
