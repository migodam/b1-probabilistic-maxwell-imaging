from replay import *
if __name__=='__main__':
    start=time.monotonic()
    call('refine.py')
    root=BASE/'refined'
    files=sorted(root.glob('fits/*_*.npz'))
    assert len(files)==45
    receipt={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (root/'sealed.json').write_text(json.dumps(receipt,indent=2))
    print('sealed',len(files),time.monotonic()-start,flush=True)
    call('refine_score.py')
    assert all(hashlib.sha256(f.read_bytes()).hexdigest()==receipt[str(f.relative_to(root))] for f in files)
    with ZipFile(BASE.parent/'pec_refined.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(root))
    print('complete',time.monotonic()-start,flush=True)

