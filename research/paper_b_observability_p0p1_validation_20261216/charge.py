"""Post-design diagnostic, no reconstruction input or reference operator.
Local electrostatic error of a P1 patch embedded in the edge formulation.
"""
from study import *
sys.path.insert(0,str(HOME/'em'))
import em_fem as fe, em_tangent as et
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from functools import lru_cache
NORM=np.linalg.norm
def rectangles(ns,nw,half):
    ds=.30/ns;dw=.024/nw
    i,j=np.indices((ns//2 if half else ns,nw)).reshape(2,-1)
    a=np.stack([i,j],axis=1)
    cells=np.stack([a,a+[1,0],a+[1,1],a+[0,1]],axis=1)
    return (cells[:,[[0,1,2],[0,2,3]]].reshape(-1,3,2)*[ds,dw]-[0 if half else .15,.012])
def double_area(T,U,order):
    # Coplanar 1/r: integrate by parts twice. Integral = -sum n_i.n_j int int |x-y| ds dt.
    def edges(Y):
        e=Y.reshape(-1,2);v=np.roll(Y,-1,axis=1).reshape(-1,2)-e
        l=NORM(v,axis=1)
        return e,v,l,v/l[:,None]
    a,v,l,V=edges(T);b,w,k,W=edges(U)
    G=np.zeros((len(a),len(b)))
    def prim(x,y):
        return .5*(x*np.sqrt(x*x+y*y)+y*y*np.arcsinh(x/np.maximum(y,1.e-30)))
    xx,ww=np.polynomial.legendre.leggauss(order)
    for r,t in zip(.5*(xx+1),.5*ww):
        p=(a+v*r)[:,None]-b[None]
        x=np.einsum('ijl,jl->ij',p,W)
        y=abs(p[:,:,0]*W[:,1]-p[:,:,1]*W[:,0])
        G+=t*(prim(x,y)+prim(k-x,y))
    G*=-(v@W.T)
    return G.reshape(len(T),3,len(U),3).sum((1,3))
@lru_cache(None)
def exact(ns,nw,half,order):
    T=rectangles(ns,nw,half)
    area=.5*.30/ns*.024/nw
    G=double_area(T,T,order)
    if half:G-=double_area(T,T[:,::-1]*[-1,1],order)
    return (G+G.T)/2/(4*np.pi*area**2)
def point_samples(tri,half):
    # Integrate uniform triangle charge on the surrounding patch. Degree five.
    a=.470142064105115;b=.101286507323456
    bary=np.array([[1/3]*3,*[np.roll([t,t,1-2*t],i) for t in (a,b) for i in range(3)]])
    weight=np.array([.225]+[.132394152788506]*3+[.125939180544827]*3)/(4*np.pi)
    p=bary@tri
    if half:
        p=np.concatenate((p,p*[1,1,-1]),axis=1);weight=np.r_[weight,-weight]
    return p,weight
def at_boundary(y,p,w,mask):
    r=cdist(y,p.reshape(-1,3))
    assert np.min(r)>1.e-8
    pot=1/r
    pot[mask]=0.
    return pot.reshape(len(y),len(p),-1)@w
def scalar_map(a,r):
    m=a.m;ns,nw=int(m['ns']),int(m['nw'])
    ids=np.sort(m['foil'][r],axis=1)
    x=a.nodal[ids]
    u=m['v'][r];w=m['w'][r];c=m['ctr'][r]
    dof,feed,F=fe.strip_basis(x,u,w,c,a.half,ns,nw)
    T=rectangles(ns,nw,a.half)
    grid=c+T[:,:,0,None]*u+T[:,:,1,None]*w
    # Map by macro cell and side of its diagonal (nearest center is not unique).
    uv=(x.mean(axis=1)-c)@np.stack([u,w],axis=1)/[.3/ns,.024/nw]+[0 if a.half else ns/2,nw/2]
    ii,jj=np.floor(uv).astype(int).T
    idx=2*(ii*nw+jj)+(uv[:,1]-jj>uv[:,0]-ii)
    mult=len(idx)//len(grid)
    assert mult in (4,9) and (np.bincount(idx)==mult).all()
    H=np.zeros((len(a.nodal),len(grid)))
    np.add.at(H,(ids,idx[:,None]),1./(3*mult))
    div=np.einsum('tij,tj->ti',F[:,1]-F[:,0],x[:,1]-x[:,0])/np.sum((x[:,1]-x[:,0])**2,axis=1)[:,None]
    sign=np.sign(div)
    C=np.zeros((len(grid),len(feed)))
    iy,iz=np.where(dof>=0)
    C[idx[iy],dof[iy,iz]]=sign[iy,iz]
    return grid,H,C
def gradients(a):
    n=len(a.nodal)
    i,j=np.divmod(a.edges,n)
    edges=sp.csc_matrix((np.tile([-1.,1.],len(i)),(np.arange(len(i)).repeat(2),np.column_stack((i,j)).ravel())),shape=(len(i),n))
    L=(edges.T@a.M@edges).tocsc()
    return L,edges.T@a.T
def corrections(a,radius=.041):
    tic=d.clock()
    m=a.m;N=len(a.nodal);NS=int(m['ns']);NW=int(m['nw'])
    C0=exact(NS,NW,a.half,18)
    quadrature=d.rel(C0,exact(NS,NW,a.half,10))
    L,D=gradients(a)
    constrained=np.zeros(N,bool)
    constrained[m['wall']]=True;mirror=np.zeros(N,bool)
    if a.half:mirror[m['mirror']]=True;constrained|=mirror
    patches=[];dpatch=[[] for _ in range(48)];errors=[];minima=[];residual=[]
    offset=0
    motion=[et.strip_motion(a,r) for r in range(12)]
    for r in range(12):
        grid,H,Q=scalar_map(a,r)
        n=Q.shape[1];sl=slice(offset,offset+n);offset+=n
        expected=(H@Q)[~constrained];actual=D[:,sl].toarray()[~constrained]
        err=d.rel(expected,-actual);errors.append(err);assert err<1e-8,err
        c=m['ctr'][r];u=m['v'][r];w=m['w'][r]
        v=a.nodal-c
        dv=v-np.clip(v@u,-.15,.15)[:,None]*u-np.clip(v@w,-.012,.012)[:,None]*w
        inner=(NORM(dv,axis=1)<radius)&~constrained
        idx=np.where(inner)[0]
        bd=np.setdiff1d(L[:,idx].indices,idx)
        assert np.max(abs(H[~(inner|constrained)]))<1e-12
        Li=L[idx,:][:,idx];Lw=L[idx,:][:,bd]
        lu=sp.linalg.splu(Li)
        Z=lu.solve(H[idx])
        p,g=point_samples(grid,a.half)
        pot=at_boundary(a.nodal[bd],p,g,mirror[bd])
        V=lu.solve(H[idx]-Lw@pot)
        F=H[idx].T@V
        residual.append(d.rel(Li@V+Lw@pot,H[idx]))
        def symmetric(Y):return .5*(Y+Y.T)
        block=Q.T@(C0-symmetric(F))@Q
        minima.append(la.eigvalsh(C0-symmetric(F))[0])
        patches.append(block)
        # Geometric derivatives, keeping connectivity and patch membership fixed.
        # dF = -Z^T [ dL_II V + dL_IB pot + L_IB dpot ].
        valid=inner.copy();valid[bd]=True
        nodes=np.flatnonzero(valid)
        selection=np.where(np.any(inner[a.tet],axis=1))[0]
        tt=a.tet[selection]
        compact=np.zeros(N,int);compact[nodes]=np.arange(len(nodes))
        A=compact[idx];B=compact[bd];loc=compact[tt]
        UU=np.zeros((len(nodes),len(grid)));UU[A]=V;UU[B]=pot
        ZZ=np.zeros_like(UU);ZZ[A]=Z
        for which,vel in enumerate(motion):
            if not np.any(vel[nodes]) and which!=r:continue
            for k in range(2 if a.half else 4):
                move=vel[:,k]
                if not np.any(move[nodes]) and which!=r:continue
                grad=a.grad[selection];Y=move[tt].swapaxes(1,2)@grad
                metric=np.trace(Y,axis1=1,axis2=2)[:,None,None]*np.eye(3)-Y-Y.swapaxes(1,2)
                val=(grad@metric@grad.swapaxes(1,2))*a.vol[selection,None,None]
                dL=fe.scatter(val,loc,loc,len(nodes),len(nodes))
                dp=np.zeros_like(p)
                if r==which:
                    if k<3:dp[:]=m['move'][r,k]
                    else:dp=(((p-c)@u)[:,:,None]*w-((p-c)@w)[:,:,None]*u)*np.pi/180.
                # Mirror symmetry leaves only the two transverse translations.
                if np.any(move[bd]) or np.any(dp):
                    t=1.e-4
                    dV=(at_boundary(a.nodal[bd]+t*move[bd],p+t*dp,g,mirror[bd])-at_boundary(a.nodal[bd]-t*move[bd],p-t*dp,g,mirror[bd]))/(2*t)
                    change=Z.T@(Lw@dV)
                else:change=0.
                dC=Q.T@symmetric(ZZ.T@(dL@UU)+change)@Q
                dpatch[4*which+k].append((sl,dC))
    assert offset==a.nstrip
    return sp.block_diag([sp.csc_matrix(p) for p in patches],format='csc'),dpatch,dict(grad_error=max(errors),patch_residual=max(residual),
                    quadrature=quadrature,min_eig=min(minima),**d.runtime(tic))
class Charge(fe.System):
    def assemble(self,f,x):
        self.coeff=fe.ETA/(2j*np.pi*f/3000)
        physical=self.R
        try:
            self.R=physical+self.coeff*self.delta
            return super().assemble(f,x)
        finally:self.R=physical
def run(n,level):
    target='C'+level[1:]
    if all(fe.path(n,target,f,bg).exists() for f in fe.TONES for bg in ('empty','sphere')):return
    a=Charge(n,level)
    a.delta,deriv,patch=corrections(a)
    print(n,target,patch,flush=True)
    for f in fe.TONES:
        for bg in ('empty','sphere'):
            t0=d.clock()
            x=fe.sphere() if bg=='sphere' else np.zeros(512)
            z,E,j,meta=a.solve(f,x)
            dz=et.cells(a,f,E);dg=et.motion(a,f,E)
            for k,els in enumerate(deriv):
                for sl,sub in els:
                    dg[k]+=(2 if a.half else 1)*a.coeff*(j[sl].T@sub@j[sl])
            sym=d.rel(dg,dg.transpose(0,2,1));check=0.
            if bg=='empty':Z0=z;E0=E
            else:check=d.rel(np.einsum('tij,t->ij',et.cells(a,f,E0,E),x),z-Z0)
            assert max(check,sym,meta['energy_error'],meta['residual'],meta['reciprocity'])<1e-6
            meta.update(patch=patch,background=bg,level=target,arm=n,frequency_mhz=f,two_background_error=check,motion_sym=sym,
                        **fe.timer(t0))
            fe.save(fe.path(n,target,f,bg),z=z,dz=dz,dg=dg,x=x,meta=json.dumps(meta))
            print(n,target,f,bg,complex(z[0,0]),meta['elapsed_s'],meta['peak_mib'],flush=True)
if __name__=='__main__':
    for lvl in sys.argv[1:]:
        for n in ['S1','S2']:run(n,lvl)
