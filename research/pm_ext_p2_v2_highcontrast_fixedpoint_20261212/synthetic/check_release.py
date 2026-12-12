"""Read-only integrity checks on the distributed synthetic evidence. No CUDA required."""
from pathlib import Path
import hashlib
import json
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SPEC=json.loads((HERE/'release_whitelist.json').read_text())
DATA=ROOT/SPEC['base']

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check():
    listed=[]
    for item in SPEC['include']:
        p=DATA/item
        assert p.exists(),p
        if p.is_dir():
            listed.extend(f for f in p.rglob('*') if f.is_file())
        else:
            listed.append(p)
    for item in SPEC['external_sources']:
        assert (ROOT/item).is_file(),item
    for item in SPEC['sibling_directories']:
        assert (ROOT/item).is_dir(),item
    for item,h in json.loads((HERE/'dev_archive.json').read_text()).items():
        assert digest(DATA/item)==h,item
    for group in ('dev1','dev2','dev3','dev4','formal','cross16'):
        base=DATA/group
        m=base/'sealed.json'
        assert digest(m)==digest(HERE/group/m.name),m
        check=json.loads(m.read_text())
        assert check['complete']
        for item,h in check['files'].items():
            f=base/item
            assert f in listed and digest(f)==h,f
        if group=='formal':
            for name,h in check['source_sha256'].items():
                p=HERE/('FORMAL_SNAPSHOT_ZH.md' if name=='FORMAL_FREEZE_ZH.md' else name)
                assert digest(p)==h,p
        print(group,len(check['files']),digest(m))
    with tarfile.open(DATA/'training_only.tar.gz','r:gz') as tar:
        for member in tar:
            name=member.name
            assert member.isfile() and not any(k in name for k in ('vault','offline','score.py'))
            p=ROOT/name.replace('FORMAL_FREEZE_ZH.md','FORMAL_SNAPSHOT_ZH.md')
            assert p.read_bytes()==tar.extractfile(member).read(),p
    for name in ('held_audit.csv','mechanism.csv'):
        assert digest(HERE/name)==digest(DATA/name),name
    print(len(listed),'artifact files,',sum(p.stat().st_size for p in listed),'bytes')

if __name__=='__main__':
    check()
