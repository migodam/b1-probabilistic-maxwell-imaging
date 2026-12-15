"""Counterfactual shifts of the lowest bare-air modes estimated without any integral data."""
from core import *
from bridge import fields,source
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import em_fem as fe
import em_tangent as et
from compare import deriv
import pymetis,gc
SOL=WORK/'fem'
CAV=WORK/'ritz';CAV.mkdir(exist_ok=True)
def factor(A):
    graph=A.astype(bool);graph.setdiag(False);graph.eliminate_zeros()
    g=graph.maximum(graph.T).tocsr();g.sort_indices()
    p=np.array(pymetis.nested_dissection(pymetis.CSRAdjacency(g.indptr,g.indices),options=pymetis.Options(seed=154))[0])
    lu=sla.splu(A[p][:,p].tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    def op(b):
        u=np.empty_like(b);u[p]=lu.solve(np.asfortranarray(b[p]));return u
    return op
def vec(n,l,bg):
    dest=CAV/f'{n}_{l}_{bg}.npz'
    if dest.exists():return load(dest)
    tic=d.clock()
    a=fields(n,l)
    ii=np.flatnonzero(a.G.diagonal()==0.)
    M=a.M
    if bg:
        m=a.ix[a.first:]
        M=M+fe.scatter(a.localM[a.first:]*d.ball(8)[a.cell,None,None],m,m,a.nd,a.nd)
    K=a.K[ii][:,ii];Ma=M[ii][:,ii]
    shift=(3.2*2*np.pi/3)**2
    O=sla.LinearOperator(K.shape,matvec=factor(K-shift*Ma),dtype='d')
    v0=np.random.default_rng(8805).normal(size=len(ii))
    w,x=sla.eigsh(K,k=1 if a.half else 3,sigma=shift,M=Ma,which='LM',tol=1.e-10,v0=v0,OPinv=O)
    err=rel(K@x,Ma@x*w);assert err<1e-6
    V=M[:,ii]@x
    freq=np.sqrt(w)*3/(2*np.pi)
    print('modes',n,l,bg,freq,d.runtime(tic),flush=True)
    safe(dest,V=V,w=w,freq=freq,err=err,nd=a.nd,**d.runtime(tic))
    return load(dest)
def replay(n,l,bg,f,branch):
    dest=CAV/f'{branch}{l}_{n}_{bg}_{stamp(f)}.json'
    if dest.exists():return read(dest)
    from full import field_space
    t=d.clock()
    coarse=vec(n,l,bg);fine=vec(n,'7',bg)
    a=field_space(n,l,branch)
    wave=2*np.pi*f/3
    x=d.ball(8) if bg else np.zeros(512)
    X=load(SOL/'local'/f'{n}_{branch}{l}.npz')['dynamic'][FOUR.index(f)]
    D=a.assemble(stamp(f),x)-1j*sp.block_diag([sp.csc_matrix((a.nd,a.nd)),*X],format='csc')
    V=np.pad(coarse['V'],((0,a.nstrip),(0,0)))
    op=factor(D)
    F=op(np.column_stack([a.rhs,V]));R=F[:,12:];F=F[:,:12]
    Q=V.T@R
    def data(z,dz):
        s,i=h.drive(z,*h.states(f,plan(n,f)[0]))
        J=deriv(dz,i,plan(n,f)[2])
        return dict(Z=z,dz=dz,S=h.read(z,f),active=s,J=J,total=la.svdvals(d.real(J)))
    def obtain(raw):
        y=la.inv(a.B.T@raw[a.nd:]);E=raw[:a.nd]@y
        return data((2 if a.half else 1)*y,et.cells(a,stamp(f),E))
    def reference(k):
        dat=get(k,n,f);g='8' if bg else ''
        return data(dat['z'+g],dat['dz'+g])
    old=obtain(F)
    err=max(rel(old[k],v) for k,v in reference(branch+l).items())
    assert err<1e-7
    refs=[(r,reference(r)) for r in [branch+'7','RWG' if branch=='A' else 'Match']]
    rows=[]
    for modes in ([[j] for j in range(len(Q))]+([list(range(len(Q)))] if len(Q)>1 else [])):
        c=np.zeros(len(Q),complex);c[modes]=(fine['w'][modes]-coarse['w'][modes])/(1j*wave*d.ETA)
        G=F-R@la.solve(np.eye(len(Q))+c[:,None]*Q,c[:,None]*(V.T@F))
        e=rel(D@G+V@(c[:,None]*(V.T@G)),a.rhs)
        assert e<1e-7
        out=obtain(G)
        for r,ref in refs:
            row=dict(layout=n,solver=branch+l,background='sphere' if bg else 'empty',GHz=f,reference=r,
               modes=''.join(str(j+1) for j in modes),err=err,residual=e,**d.runtime(t))
            for k,v in out.items():
                row[k+'_raw']=rel(old[k],ref[k]);row[k+'_shift']=rel(v,ref[k])
            rows.append(row)
    d.dump(dest,rows);print('shift',n,l,bg,f,branch,d.runtime(t),flush=True)
    return rows
def run():
    rows=[];control=[]
    for l,n,bg in product(['2','4','5','6','7'],ARP,[0,1]):
        if not (SOL/'mesh'/f'{n}_D{l}.npz').exists() and l!='2':continue
        v=vec(n,l,bg)
        for k,f in enumerate(v['freq']):
            rows.append(dict(layout=n,mesh=l,background='sphere' if bg else 'empty',mode=k+1,GHz=f,edge_dof=int(v['nd']),residual=float(v['err']),sec=float(v['sec'])))
        gc.collect()
    record('air_modes.csv',rows)
    for l,n,bg,branch in product(['2','5'],['S2','S1'],[0,1],['D','A']):
        if not has(branch+'7'):continue
        for f in ([3.,3.5] if n=='S2' else [3.]):
            control+=replay(n,l,bg,f,branch)
            gc.collect()
        record('mode_shift.csv',control)
if __name__=='__main__':run()
