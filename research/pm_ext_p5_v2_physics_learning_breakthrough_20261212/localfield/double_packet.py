"""Offline protocol. Send 48 fixed materials, no ground truth, noise, keys or predictions."""
from packet import *
def main(op,group,path):
    assert group=='old'  # One bundle covers both groups.
    if op=='make':
        z0=json.loads((Z/'evidence/witness_seal.json').read_text())
        assert z0['complete'] and len(z0['files'])==24
        files=[U/'ports.py',U/'gpu.py',H/'contract.py',H/'physics.py',P/'rf.py',F/'refine/kernel3.py',L/'design.py',L/'network.py',Z/'double_check.py']
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for item in files:z.write(item,item.relative_to(ROOT))
            add(z,S/'legal/design.npz',['frequency_ghz','hold_frequency_ghz','gamma','background_s','n','n_truth'])
            for item in z0['files']:
                p=K/item
                with np.load(p) as a:
                    b=io.BytesIO()
                    np.savez_compressed(b,a=a['baseline'],b=a['history'][-1])
                    z.writestr('testpair/'+p.name,b.getvalue())
    else:
        assert op=='receive'
        out=K/'precision';out.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                assert re.fullmatch(r'(old|seam)0[0-5]_(70|80)_A\.(npz|json)',name)
                p=out/name
                if not p.exists():
                    q=p.with_suffix('.part')
                    q.write_bytes(z.read(name));q.replace(p)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
