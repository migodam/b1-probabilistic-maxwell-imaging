"""Exploratory counterexample. All fits here use the same known sphere at iteration zero."""
from fit_b import *
root=OUT/'starts'
def groups():
    s=read(OUT/'picks.json')
    c=list(dict.fromkeys([s[i] for i in ('S1','S2','R','PL3','PL4','D')]+['B031']))
    return dict(new=['G019','G013','R007']+sorted(p.stem for p in (OUT/'legal/new').glob('*.npz') if p.stem not in ('G019','G013','R007')),confirm=c,nom8=['G019','G013'])
def path(n,k,j,lim=48):
    return root/('fits' if lim==48 else 'long')/k/n/f'{j+1:02d}.npz'
def modelset(n):
    return [assembled(n,f) for f in h.FS],[config(getplan(n),f) for f in h.FS]
def cosine(a,b):return float(a@b/la.norm(a)/la.norm(b))
def start(n):
    ts=d.clock();a,c=modelset(n)
    b=d.ball(8)
    f=v.Raw(a,c,dict(y=np.zeros((1,4,20,10),complex)),0,'empty',n)
    J=f.evaluate(np.zeros(512))[0]
    u=J@b;z=f.evaluate(b)[1];r=cosine(u,z)
    s=dict(id=n,alignment=r,linear=la.norm(u),finite=la.norm(z),**d.runtime(ts))
    print('CAL',n,r,flush=True)
    for k,ns in groups().items():
        if n not in ns:continue
        for j in range(8):
            y=loady(n,k,j)[None]
            for lim in (48,144):
                p=path(n,k,j,lim);p.parent.mkdir(exist_ok=True,parents=True)
                if not p.exists():
                    st=d.clock()
                    q=v.Raw(a,c,dict(y=y),0,'empty',n)
                    ans=v.solve(q,'primary',lim,start=b)
                    safe(p,**ans,limit=lim,setup=0.,setup_cpu=0.,**d.runtime(st))
                if str(np.load(p)['stop'])!='limit':break
    print('DONE',n,flush=True)
    return s
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    with get_context('spawn').Pool(int(sys.argv[1])) as w:rows=w.map(start,groups()['new'],chunksize=1)
    d.table(root/'calibration.csv',rows)
