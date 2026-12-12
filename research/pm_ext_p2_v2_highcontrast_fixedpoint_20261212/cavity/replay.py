"""Frozen paired run. Offline scoring starts only when all online results are sealed."""
from model import *
import subprocess,hashlib,time
from zipfile import ZipFile,ZIP_DEFLATED
def call(name,*args):
    subprocess.run([sys.executable,'-u','-B',str(HERE/name),*args],cwd=HERE.parents[2],check=True)
def main():
    BASE.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    call('test.py')
    call('cie.py')
    call('generate.py')
    # Lock held-out data out of the training process's input tree.
    targets=['24','32','32_cut']
    for s in targets:
        p=BASE/s/'vault'
        if p.exists():p.rename(p.with_name('offline'))
    call('formal.py')
    files=sorted((BASE/'formal').glob('*_*.npz'))
    assert len(files)==72
    receipt={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (BASE/'sealed.json').write_text(json.dumps(receipt,indent=2))
    for s in targets:
        p=BASE/s/'offline';p.rename(p.with_name('vault'))
    print('Sealed',len(files),time.monotonic()-start,flush=True)
    call('score.py','formal',*targets)
    call('cone.py')
    assert all(hashlib.sha256(f.read_bytes()).hexdigest()==receipt[f.name] for f in files)
    print('Scored',time.monotonic()-start,flush=True)
    with ZipFile(BASE.parent/'pec.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(BASE.rglob('*')):
            if p.is_file() and 'tiny' not in p.parts and 'early' not in p.parts:z.write(p,p.relative_to(BASE))
    print('complete',flush=True)
if __name__=='__main__':main()
