"""Check training isolation, seal digests and provenance without CUDA or external services."""
import hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
ART=ROOT/'.artifacts'/HERE.parent.name/'synthetic2'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check():
    spec=json.loads((HERE/'release_whitelist.json').read_text())
    paths=[]
    assert ROOT/spec['base']==ART
    for name in spec['include']:
        p=ART/name
        assert p.exists(),p
        if p.is_dir():
            paths.extend(f for f in p.rglob('*') if f.is_file() and f.suffix in ('.json','.npz','.csv'))
        else:paths.append(p)
    for name in spec['external_sources']:
        assert (ROOT/name).is_file(),name
    for tag in ('bench','start_error','dev_first','dev','formal'):
        suffix='_map.json' if tag=='start_error' else '_mapping.json'
        manifest=json.loads((ART/(tag+suffix)).read_text())
        package=ART/(tag+'.tgz')
        assert digest(package)==manifest['archive'],tag
        with tarfile.open(package) as tar:
            assert set(tar.getnames())==set(manifest['files'])
            for member in tar:
                assert not any(k in member.name for k in ('vault','scores','evaluate.py','score.py','ref32','runtime_private'))
                assert member.isfile()
                data=tar.extractfile(member).read()
                assert hashlib.sha256(data).hexdigest()==manifest['files'][member.name]
                if tag=='formal':assert (ROOT/member.name).read_bytes()==data,member.name
        print(tag,manifest['archive'])
    for tag in ('dev','formal'):
        directory=ART/tag
        p=directory/'sealed.json'
        assert digest(p)==digest(HERE/tag/p.name)
        receipt=json.loads(p.read_text())
        assert receipt['complete']
        for k,h in receipt['files'].items():
            assert directory/k in paths and digest(directory/k)==h,k
        if tag=='formal':
            for k,h in receipt['source_sha256'].items():assert digest(HERE/k)==h,k
        print(tag,'sealed',digest(p),len(receipt['files']))
    receipts={p.stem:p for p in (ART/'formal'/'readout').glob('*.json')}
    assert set(receipts)=={f'{kind}_{n}' for n in (12,16,24,32) for kind in ('h1','h2')}
    assert digest(ART/'formal'/'assurance.json')=='72f2ec5330881278de5be8d23eb6cfb1b7ca7598fe436f457b966d631d234c8f'
    assert digest(ART/'formal'/'replay.json')=='7baee1b21938c33b9c7e4540dff15b2e16d911332c19f39623b94c81b6f34ef1'
    assert digest(HERE/'formal'/'portfolio.json')=='e34685a2b6ed3dbc256f93813d99352cad2ff528d8525f259209f86ce0fe1e58'
    for p in receipts.values():
        receipt=json.loads(p.read_text())
        assert receipt['tag']==p.stem and len(receipt['files'])==9
        assert receipt['script']==digest(HERE/'regrid.py')
        for k,h in receipt['files'].items():
            assert p.parent/k in paths and digest(p.parent/k)==h,k
    print(len(paths),'artifacts,',sum(p.stat().st_size for p in paths),'bytes')
if __name__=='__main__':check()
