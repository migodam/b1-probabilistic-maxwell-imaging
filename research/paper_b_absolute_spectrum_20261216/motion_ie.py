"""Rigid-motion columns for the two integral discretisations, both backgrounds."""
from integral import *
import rugged
from types import SimpleNamespace
tang=rugged.tang
GDIR=WORK/'fem/dg';GDIR.mkdir(parents=True,exist_ok=True)
def dgfile(n,t,f,bg):return GDIR/f'{n}_{t}_{stamp(f)}_{bg}.npz'
def one(job):
    n,t,f=job
    def path(bg):return dgfile(n,t,f,bg)
    if path('sphere').exists():return
    start=d.clock()
    if t=='RWG' and n=='S1':
        for bg,q in zip(['empty','sphere'],np.load(OLD/'locked'/f'deriv_{f}.npz')['dg']):safe(path(bg),dg=q)
        return job
    y=get(t,n,f);m,B,w=make(n,8,14,2,t!='RWG')
    Z,a,b,_=matrix(m,w,8,14,2,f)
    Z+=d.RS*rwg.mass(m)
    if t=='Mgap':B=gap(m,n,14,2,w,.3/14)
    geom=SimpleNamespace(m=m,g=geo(n),wall=w,k=2*np.pi*f/3.)
    X,F,G,P=coupled(m,f,8)
    z0,i0,e0=drive(Z,B);z1,i1,e1=drive(Z-X,B)
    err=max(rel(z0,y['z']),rel(z1,y['z8']))
    assert err<1e-9
    pol=np.zeros((1536,12),complex)
    ix=np.repeat(d.ball(8)>0,3)
    pol[ix]=2j*np.pi*f/(3*d.ETA)*(P@i1)
    cat=np.hstack((i0,i1));W=np.empty((2,48,12,12),complex)
    for j in range(12):
        for r,(i,L,F) in enumerate(tang.one_strip(geom,j)):
            sl=slice(i,i+len(L));u=L@cat
            W[0,4*j+r]=i0[sl].T@u[:,:12]
            W[1,4*j+r]=i1[sl].T@(u[:,12:]-F.T@pol)
    W+=W.transpose(0,1,3,2)
    for bg,q in zip(['empty','sphere'],W):safe(path(bg),dg=q,err=err,**d.runtime(start))
    return job,err,d.runtime(start)
if __name__=='__main__':
    tang.lib()
    pool(one,product(ARP,sys.argv[1:] or ['RWG','Match','Mgap'],FOUR),2)
