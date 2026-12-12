"""Generate all cases once, call isolated training, certify the estimates, then score."""
from replay import *
from cover import Cover,upper
from generate import project
import coded_score
ROOT=BASE/'transfer'
def phantom(seed,n):
    rng=np.random.default_rng(seed)
    parts=[]
    for j in range(int(rng.integers(2,5))):
        center=rng.uniform(-.19,.19,3)
        rad=rng.uniform(.12,.32,3)
        rot=np.linalg.qr(rng.normal(size=(3,3)))[0]
        exponent=rng.uniform(1.6,4.5)
        height=1. if j==0 else rng.uniform(.48,1.)
        parts.append((center,rad,rot,exponent,height))
    hole=rng.uniform()<.5
    center=parts[0][0]+rng.uniform(-.055,.055,3)
    spread=parts[0][1]*rng.uniform(.38,.66,3)
    def value(p):
        v=np.zeros(len(p))
        for c,a,u,powr,h in parts:
            contained=np.sum(abs((p-c)@u/a)**powr,axis=1)<1
            v=np.maximum(v,contained*h)
        if hole:v[np.sum(((p-center)@parts[0][2]/spread)**2,axis=1)<1]=0.
        return v
    g=grid(n)
    return np.mean([value(g+o/n) for o in grid(4)],axis=0),len(parts),hole
def generate(root=ROOT,seed_offset=0,prefix="random"):
    rows=[]
    profile=Cover()
    for n in (24,32):
        phi,lam=basis(n)
        a=phi.reshape(-1,len(lam))
        blank,bh,_=measure(FREQ,lam,np.zeros((len(lam),)*2))
        b,hb,_=profile.physical(blank,bh)
        path=root/'Cover'/str(n)
        for d in ('legal','offline'):(path/d).mkdir(parents=True,exist_ok=True)
        for i in range(18):
            seed=912612+i+seed_offset
            key=f'{prefix}{i+1:02d}'
            e=(6,9,12)[(i+i//6)%3]
            g,parts,hole=phantom(seed,n)
            g*=e-1
            t=a.T@(a*np.repeat(g,3)[:,None])
            s,h,audit=measure(FREQ,lam,t)
            S,H,r=profile.physical(s,h)
            S=upper(S)
            err=norm(profile.decode(S)-s)/norm(s)
            assert max(r,err,audit['residual'])<1e-10 and audit['smax']<=1+1e-9
            rng=np.random.default_rng(711991+i+seed_offset)
            def noisy(x):
                return x+NOISE*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))/np.sqrt(2.)
            sn=noisy(S);hn=noisy(H)
            np.savez_compressed(path/'legal'/(key+'.npz'),data=sn[:-1])
            np.savez_compressed(path/'offline'/(key+'.npz'),S=S,H=H,sn=sn,hn=hn,b=upper(b),hb=hb,x=project(g,n),xs=g)
            rows.append(dict(id=f'pm_p2_v2_pec500_20261212_{key}_n{n}_Cover',case=key,n=n,seed=seed,eps=e,parts=parts,
                hole=int(hole),ave=g.mean(),peak=g.max(),decoding=err,loading=r,
                n_train=sn[:-1].size,n_h1=hn[:-1].size,n_h2=sn[-1].size,**audit))
            print('prepared',n,key,flush=True)
    save_csv(root/'generated.csv',rows)
if __name__=='__main__':
    start=time.monotonic()
    if not (ROOT/'generated.csv').exists():generate()
    call('transfer_fit.py')
    files=sorted(ROOT.glob('Cover/fits/random*.npz'))
    assert len(files)==108
    receipt={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (ROOT/'sealed.json').write_text(json.dumps(receipt,indent=2))
    print('sealed',len(files),time.monotonic()-start,flush=True)
    coded_score.main(ROOT,('Cover',),Cover)
    assert all(hashlib.sha256(f.read_bytes()).hexdigest()==receipt[str(f.relative_to(ROOT))] for f in files)
    with ZipFile(BASE.parent/'pec_transfer.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(ROOT))
    print('complete',time.monotonic()-start,flush=True)
