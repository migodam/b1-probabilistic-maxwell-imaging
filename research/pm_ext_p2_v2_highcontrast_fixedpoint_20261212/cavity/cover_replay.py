"""Same full modal truth as main experiment, raw 4-port observations only."""
from replay import *
from cover import Cover,check,upper
import coded_source,coded_score
def diagnostics(root):
    c=Cover()
    results=[]
    for n in ('24','32'):
        for f in sorted((root/'Cover'/n/'offline').glob('*.npz')):
            with np.load(BASE/n/'vault'/f.name) as z:S=z['S'];blank=z['b']
            with np.load(f) as z:clean=z['S'];noisy=z['sn']
            rec=c.decode(clean)
            err=norm(rec-S)/norm(S)
            assert err<1e-10
            hat=c.decode(noisy)
            results.append(dict(case=f.stem,n=n,rel=err,sigma=norm(hat[:-1]-S[:-1])/np.sqrt(S[:-1].size)/NOISE,
                   signal=norm(hat[:-1]-S[:-1])/norm(S[:-1]-blank[:-1]),raw=norm(hat[:-1]-S[:-1])/norm(S[:-1])))
    save_csv(root/'decoding.csv',results)
    save_csv(root/'lines.csv',[dict(k=k,i=i,j=j,r=r,s=s,re=c.refl.real,im=c.refl.imag) for k,(i,j,r,s) in enumerate(c.active)])
if __name__=='__main__':
    start=time.monotonic()
    check()
    root=BASE/'cover'
    coded_source.main(('Cover',),Cover,'cover')
    call('cover_fit.py')
    files=sorted(root.glob('*/fits/*_*.npz'))
    assert len(files)==36
    receipt={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (root/'sealed.json').write_text(json.dumps(receipt,indent=2))
    print('sealed',len(files),time.monotonic()-start,flush=True)
    coded_score.main(root,('Cover',),Cover)
    diagnostics(root)
    assert all(hashlib.sha256(f.read_bytes()).hexdigest()==receipt[str(f.relative_to(root))] for f in files)
    with ZipFile(BASE.parent/'pec_cover.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(root))
    print('complete',time.monotonic()-start,flush=True)
