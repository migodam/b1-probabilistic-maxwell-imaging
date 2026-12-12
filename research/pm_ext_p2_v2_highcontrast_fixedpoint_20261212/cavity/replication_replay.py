"""New material and repeat runs. No offline data supplied to the fitting program."""
from replay import *
from transfer_replay import generate
ROOT=BASE/'replication'
def main():
    if not (ROOT/'generated.csv').exists():generate(ROOT,1000,'replica')
    call('replication_fit.py')
    files=sorted((ROOT/'fits').glob('*.npz'))
    assert len(files)==144
    receipt={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (ROOT/'sealed.json').write_text(json.dumps(receipt,indent=2))
    print('sealed',len(files),flush=True)
    with ZipFile(BASE.parent/'pec_replication.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(ROOT))
    print('ready for offline scoring',flush=True)
if __name__=='__main__':main()
