"""Write legitimate observations only. This process must finish before inversion."""
from contract import *
from collect import bundle
def emit(label):
    manifest=[]
    for b,(q,items) in enumerate(specimens(label)):
        data=[dict(np.load(ROOT/label/(basename(*r)+'.npz'))) for r in items]
        f=data[0]['f'][:-1]
        for size in (SIZES[:-1] if label=='primary' else ('F16',)):
            out=[]
            for j,(r,(i,_,e,s)) in enumerate(zip(data,items)):
                seed=470020+i
                S=cal(r['T'][:-1]);base=cal(r['T0'][:-1])
                if size=='F16':Y=noise(S,base,s,seed)
                else:
                    ix=groups(size)
                    S,base=subset(S,ix),subset(base,ix)
                    gen=np.random.default_rng(seed+2777)
                    w=gen.standard_normal((2,len(f),20,4,4))
                    z=(w[0]+1j*w[1])[:,:len(ix)]
                    Y=S+z*(norm(S-base)/norm(z)*10.**(-s/20))
                out.append(Y)
                manifest.append(dict(id=oid(label,b,j,size),batch=b,row=j,obj=i,q=q,eps=e,snr=s,layout=size,
                  err=norm(Y-S)/norm(S-base),seed=seed+(0 if size=='F16' else 2777),file=trainfile(label,b,size).name))
            p=trainfile(label,b,size);p.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(p,S=out,q=q,f=f,snr=[r[-1] for r in items])
    save_csv(ROOT/label/'index.csv',manifest)
    bundle(label);bundle('obs_'+label)
if __name__=='__main__':emit(sys.argv[1])

