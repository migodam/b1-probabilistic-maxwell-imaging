"""Active data only. No access to the simulated geometry in transfer/waves."""
from cross_fit import names,Weighted
from common_b import *
from multiprocessing import get_context
root=OUT/'transfer'
def path(n,m,j,l=48):return root/('fits' if l==48 else 'long')/n/m/f'{j+1:02d}.npz'
def fit(n):
    st=d.clock()
    us,s,_=la.svd(np.load(OUT/'cross'/f'{n}.npz')['B'],full_matrices=False)
    a=[assembled(n,f) for f in h.FS];cfg=[config(getplan(n),f) for f in h.FS]
    pre=d.runtime(st);choices=[]
    for j in range(8):
        y=np.load(root/'legal'/n/f'{j+1:02d}.npz')['y']
        for m in ('E','S'):
            for lim in (48,144):
                dest=path(n,m,j,lim)
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    t=d.clock();q=Weighted(a,cfg,dict(y=y),0,n,m,us,s)
                    sol=v.solve(q,'primary',lim)
                    safe(dest,**sol,limit=lim,setup=pre['sec'],setup_cpu=pre['cpu'],**d.runtime(t))
                    pre=dict(sec=0.,cpu=0.)
                    print(n,m,j+1,lim,sol['stop'],len(sol['hist']),flush=True)
                if str(np.load(dest)['stop'])!='limit':break
        e=la.norm(np.load(path(n,'E',j))['raw'])/40
        choices.append(dict(index=j,train=e,chosen='S' if e>1.25 else 'E'))
    d.table(root/f'decisions_{n}.csv',choices)
if __name__=='__main__':
    with get_context('spawn').Pool(int(sys.argv[1])) as w:w.map(fit,names(),chunksize=1)
