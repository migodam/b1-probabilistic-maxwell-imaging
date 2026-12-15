"""An attainable fractional objective for S1 bounds what a trace certificate could prove."""
from certificates import *
def cost(F,ridge):
    x=np.zeros((120,512))
    if ridge>=0:
        s,U=la.eigh(F[512:,512:])
        keep=(s+ridge)>(s[-1]+ridge)*1e-11
        x=-(U[:,keep]/(s[keep]+ridge))@(U[:,keep].T@F[512:,:512])
    P=np.vstack((np.eye(512),x))
    K=P.T@F@P+max(0,ridge)*(x.T@x)
    eig=la.eigvalsh((K+K.T)*.5)
    return dict(uniform_rank=int(sum(eig>=1)),truncated=float(np.minimum(eig,1.).sum()),
                min_eig=eig[0],stationary=0 if ridge<0 else la.norm((F[512:,512:]+max(0,ridge)*np.eye(120))@x+F[512:,:512])/la.norm(F[512:,:512]))
if __name__=='__main__':
    rows=[]
    for l in sys.argv[1:]:
        t=d.clock()
        with profiles(l,'sphere') as (F,ops):
            for p,method in [(-1,'known'),(0,'removed'),(3,'soft')]:
                item=dict(solver=l,assembly=method,**cost(F,p),**d.runtime(t))
                rows.append(item);print(item,flush=True)
        record('uniform_information.csv',rows)
