"""Generate new blinded 3-band observations. Run before compare.py in a different process."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import objects3 as geom
from field import *
A=ROOT/'vpd_evidence'
BANDS=np.array([[1.067,1.10,1.135,1.16,1.185,1.246],[.997,1.002,1.007,1.012,1.017,1.022],[.997,1.022,1.067,1.10,1.185,1.246]])
def fresh(i):
    # Reuse the generator with a separate seed stream, never rewrite a historical recipe.
    from types import FunctionType
    from types import SimpleNamespace as NS
    p=361215000+i
    rng=NS(Generator=np.random.Generator,PCG64=lambda _:np.random.PCG64(p))
    proxy=NS(**{**vars(np),'random':rng})
    get=FunctionType(geom.metadata.__code__,{**vars(geom),'np':proxy})
    m=dict(get(i),seed=p,peak=9 if i<=4 else 12,cohort='bands',generator='Paper A fresh')
    generate=FunctionType(geom.make.__code__,{**vars(geom),'metadata':lambda _:m},argdefs=geom.make.__defaults__)
    return generate(i,16,samples=5),m
def main(batch=0,only=None):
    dst=A/'truth_bands';dst.mkdir(parents=True,exist_ok=True)
    obs=A/'obs_bands';obs.mkdir(parents=True,exist_ok=True)
    fs=fc*np.unique(np.r_[BANDS.ravel(),1.318]);indices=[np.searchsorted(fs,fc*np.r_[b,1.318]) for b in BANDS]
    for i in (only or range(1,9)):
        if batch and 1+(i-1)%2!=batch:continue
        path=dst/('g%d.npz'%i)
        if path.exists():continue
        t0=time()
        x,m=fresh(i)
        mask=x>0
        T=[];T0=[];logs=[]
        for j,raw in enumerate(cavity(16,300,f=fs,mask=mask,level=1)):
            if '--cpu' in sys.argv:
                single,e=direct(raw,x[mask],loss(fs)[j])
                u=single[None];r=[e]
                blank=raw[-18:,-18:]+np.eye(18)/3
                v=blank[:,:M]@np.linalg.inv(np.eye(M)-1j*H0*blank[:M,:M])
            else:
                from capture import currents
                u,r,v=currents(raw,x[mask][None],loss(fs)[j])
            sym=norm(u[0,:M]-u[0,:M].T)/norm(u[0,:M])
            assert sym<1e-8 and np.linalg.svd(cal(u[0]),compute_uv=False)[0]<1+1e-9
            T.append(u[0]);T0.append(v);logs.append([fs[j],float(r[0]),sym])
            del raw
        np.savez_compressed(path,x=x,T=T,T0=T0,f=fs,log=logs,band_ix=indices,meta=json.dumps(m),wall=time()-t0)
        print('acquired',i,'seconds',round(time()-t0,2),flush=True)
    if batch or only:return
    for b in range(6):
        ix=indices[b//2][:-1]
        y=[]
        for j in range(4):
            i=4*(b%2)+j+1
            with np.load(dst/('g%d.npz'%i)) as r:
                y.append(noise(cal(r['T'][ix]),cal(r['T0'][ix]),60.,461215000+i))
        np.savez_compressed(obs/('b%02d.npz'%b),S=y,q=300,f=fs[ix],snr=[60.]*4)
    print('observation packets complete')
if __name__=='__main__':
    if '--only' in sys.argv:
        main(only=list(map(int,sys.argv[sys.argv.index('--only')+1:])))
        sys.exit(0)
    if '--cpu' in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=2) as jobs:list(jobs.map(main,[1,2]))
    main()
