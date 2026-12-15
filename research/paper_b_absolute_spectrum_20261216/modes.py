"""Resonances of the closed PEC air cavity, no strips or port circuits."""
from core import *
import em_fem as fe
import pymetis
import scipy.sparse.linalg as sla
from integral import rwg
FOLDER=WORK/'modes';FOLDER.mkdir(exist_ok=True)
def path(mode,n,level):
    return FOLDER/f'{mode}_{n}_{level}.json'
def finite(n,level,mesh=None):
    dest=path('FE',n,level)
    if dest.exists():return read(dest)
    t=d.clock()
    a=fe.System(n,level,mesh=mesh)
    ii=np.flatnonzero(a.G.diagonal()==0.)
    K=a.K[ii][:,ii];M=a.M[ii][:,ii]
    shift=(3.22*2*np.pi/3)**2
    A=K-shift*M
    graph=A.astype(bool);graph.setdiag(False);graph.eliminate_zeros()
    g=graph.maximum(graph.T).tocsr();g.sort_indices()
    p=np.array(pymetis.nested_dissection(pymetis.CSRAdjacency(g.indptr,g.indices),options=pymetis.Options(seed=154))[0])
    lu=sla.splu(A[p][:,p].tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    def op(b):
        u=np.empty_like(b);u[p]=lu.solve(b[p]);return u
    O=sla.LinearOperator(A.shape,matvec=op,dtype='d')
    v0=np.random.default_rng(8805).normal(size=len(p))
    w,x=sla.eigsh(K,k=1 if a.half else 3,sigma=shift,M=M,which='LM',tol=1.e-10,v0=v0,OPinv=O)
    rows=[]
    for k,lam in enumerate(w):
        err=rel(K@x[:,k],lam*(M@x[:,k]))
        assert err<1e-6
        val=np.sqrt(lam)*3/(2*np.pi)
        rows.append(dict(form='FE',layout=n,level=level,idx=k+1,dof=len(p),GHz=val,mode_residual=err,**d.runtime(t)))
    d.dump(dest,rows)
    return rows
def boundary(n,nw):
    # X-wall nulls. Minimise the current along an interior PEC mode with
    # fixed normalisation. Interior nulls are also nearly non-radiating.
    dest=path('IE',n,nw)
    if dest.exists():return read(dest)
    t=d.clock()
    m,_,_=d.structure(geo(n),nw,14,'wall',2)
    seed=[3.01] if n=='S1' else [3.01,3.34,3.54]
    def evaluate(f):
        return rwg.impedance(m,2*np.pi*f/3.)
    rows=[]
    for k,guess in enumerate(seed):
        Z=evaluate(guess)
        v=np.sin(np.arange(len(Z))*1.392+1.3)
        u=la.lu_factor(Z.imag)
        for j in range(11):
            v=la.lu_solve(u,v)
            v/=la.norm(v)
        # Bordered Newton solve with finite secant derivative.
        x=guess;left=x-.0002;Z0=evaluate(left)
        for it in range(8):
            a=Z.imag;b=(a-Z0.imag)@v/(x-left)
            C=np.block([[a,b[:,None]],[v[None,:],np.zeros((1,1))]])
            step=la.solve(C,np.r_[-a@v,0.])
            v+=step[:-1];v/=la.norm(v)
            left=x;Z0=Z;x+=step[-1]
            if abs(step[-1])<5e-12:break
            Z=evaluate(x)
        Z=evaluate(x)
        residual=la.norm(Z.imag@v)/la.norm(Z.imag)*np.sqrt(len(v))
        assert residual<1.e-8, (n,nw,k,x,residual)
        rows.append(dict(form='IE',layout=n,level=nw,idx=k+1,dof=len(v),GHz=x,mode_residual=residual,
            real_residual=la.norm(Z.real@v)/la.norm(Z.imag)*np.sqrt(len(v)),power=float(v@Z.real@v),**d.runtime(t)))
        print('IE',n,nw,k,x,rows[-1]['real_residual'],flush=True)
    d.dump(dest,rows)
    return rows
def worker(job):
    a,b,c=job
    y=(finite if a=='FE' else boundary)(b,c)
    return a,b,c,[x['GHz'] for x in y]
def table():
    data=[]
    for p in sorted(FOLDER.glob('*.json')):data.extend(read(p))
    for r in data:
        for k in ['real_residual','power']:r.setdefault(k,'')
        r['analytic_GHz']=1.5*np.hypot(1/.76,1/.66) if r['layout']=='S1' else ''
    if data:record('modes.csv',data)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='table':table()
    else:
        jobs=[('FE',n,k) for k,n in product(['L2','L2r','L3'],ARP)]+[('IE',n,k) for k,n in product([6,8,10],ARP)]
        pool(worker,jobs,2)
        table()
