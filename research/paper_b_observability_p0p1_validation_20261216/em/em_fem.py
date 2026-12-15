"""Real tetrahedral Whitney 1-forms and independent impressed strip current fluxes.
Units of length lambda0, distance per c=1 free-space phase period at 3 GHz.
No transfer networks, load tables or EM kernel from the parent calculation are used.
"""
from em_base import *
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from numpy.linalg import inv,norm,eigvalsh
from scipy.linalg import solve

def scatter(x,i,j,m,n):
    a,b=x.shape[1:]
    rows=np.broadcast_to(i[:,:,None],x.shape).ravel()
    cols=np.broadcast_to(j[:,None,:],x.shape).ravel()
    vals=x.ravel()
    keep=(rows>=0)&(cols>=0)
    out=sp.coo_matrix((vals[keep],(rows[keep],cols[keep])),shape=(m,n)).tocsc()
    out.sum_duplicates();out.sort_indices()
    return out

def gradients(x):
    """d+1 points in R^3. Gradients tangential to their own simplex."""
    dx=x[:,1:]-x[:,:1]
    if dx.shape[1]==3:
        v=abs(np.linalg.det(dx))/6.
        g=np.linalg.inv(dx).swapaxes(1,2)
    else:
        v=norm(np.cross(dx[:,0],dx[:,1]),axis=1)*.5
        g=inv(dx@dx.swapaxes(1,2))@dx
    return v,np.concatenate((-np.sum(g,axis=1,keepdims=True),g),axis=1)

def whitney(g):
    m,n=g.shape[:2]
    left,right=np.triu_indices(n,1)
    B=np.zeros((m,n,len(left),3))
    e=np.arange(len(left))
    B[:,left,e]=g[:,right];B[:,right,e]=-g[:,left]
    return B

def local_mass(B,C,vol):
    """Exact bilinear integral of affine vector fields at the simplex vertices."""
    n=B.shape[1]
    M=(np.einsum('tpir,tpjr->tij',B,C,optimize=True)
       +np.einsum('tir,tjr->tij',B.sum(axis=1),C.sum(axis=1),optimize=True))
    return M*(vol/(n*(n+1)))[:,None,None]

def strip_basis(x,v,w,c,half,ns,nw):
    # RT0 on coarser coplanar macrofacets. L1–L3 use four subtriangles per face.
    m=len(x)
    ds=.30/ns;dw=.024/nw
    u=(x-c)@v/ds+(0 if half else ns*.5)
    t=(x-c)@w/dw+nw*.5
    sub=3 if m==(ns if half else 2*ns)*nw*9 else 2
    assert m==(ns if half else 2*ns)*nw*sub**2
    assert np.max(abs(sub*u-np.rint(sub*u)))<1e-7 and np.max(abs(sub*t-np.rint(sub*t)))<1e-7
    iu=np.floor(u.mean(axis=1)).astype(int)
    it=np.floor(t.mean(axis=1)).astype(int)
    which=(u.mean(axis=1)-iu>t.mean(axis=1)-it)
    U=iu[:,None]+np.stack([np.zeros(m,int),which,np.ones(m,int)],axis=1)
    T=it[:,None]+np.stack([np.zeros(m,int),~which,np.ones(m,int)],axis=1)
    nv=(ns+1)*(nw+1)
    vertex=(nw+1)*U+T
    a=np.roll(vertex,1,axis=1);b=np.roll(vertex,-1,axis=1)
    i=np.minimum(a,b);j=np.maximum(a,b)
    left=i//(nw+1);right=j//(nw+1);lo=i%(nw+1);hi=j%(nw+1)
    sign=np.sign((left-U)*(hi-lo)-(lo-T)*(right-left))
    assert np.min(abs(sign))==1
    uniq,pos,n=np.unique(i*nv+j,return_counts=True,return_inverse=True)
    pos=pos.reshape(m,3)
    assert np.all((n==2*sub**2)|(n==sub**2))
    mid=0 if half else ns//2
    central=((uniq//nv)//(nw+1)==mid)&((uniq%nv)//(nw+1)==mid)
    keep=(n==2*sub**2)|(central&half)
    index=np.where(keep,np.cumsum(keep)-1,-1)
    dof=index[pos]
    feed=central[keep].astype(float)
    assert feed.sum()==nw
    anchor=c+(U-(0 if half else ns*.5))[:,:,None]*ds*v+(T-nw*.5)[:,:,None]*dw*w
    basis=(x[:,:,None,:]-anchor[:,None,:,:])*sign[:,None,:,None]/(ds*dw)
    return dof,feed,basis

def encode(nodes,n):
    i,j=np.triu_indices(nodes.shape[1],1)
    return nodes[:,i].astype(np.int64)*n+nodes[:,j]

class System:
    def __init__(self,arm,level,mesh=None):
        t=start()
        self.arm=arm;self.level=level;self.half=arm=='S1'
        self.m=m=load(mesh_path(arm,level)) if mesh is None else mesh
        self.nodal=x=m['xyz'];self.cell=m['cell'];self.first=len(m['tet'])-len(m['cell'])
        self.tet=tet=np.sort(m['tet'],axis=1)
        vertex=len(x)
        ids=encode(tet,vertex)
        edges=np.unique(ids)
        if self.half:
            skip=np.unique(encode(np.sort(m['mirror'],axis=1),vertex))
            assert np.isin(skip,edges).all()
            edges=np.setdiff1d(edges,skip,assume_unique=True)
        def number(idx):
            p=np.searchsorted(edges,idx)
            return np.where(edges[np.minimum(p,len(edges)-1)]==idx,p,-1).astype(np.int32)
        self.edges=edges
        self.ix=ix=number(ids)
        self.nd=nd=len(edges)
        self.vol,self.grad=gradients(x[tet])
        i,j=np.triu_indices(4,1)
        self.curl=2*np.cross(self.grad[:,i],self.grad[:,j])
        self.localM=local_mass(whitney(self.grad),whitney(self.grad),self.vol)
        self.M=scatter(self.localM,ix,ix,nd,nd)
        locK=self.curl@self.curl.swapaxes(1,2)*self.vol[:,None,None]
        self.K=scatter(locK,ix,ix,nd,nd)
        wall=np.sort(m['wall'],axis=1)
        area,g=gradients(x[wall]);L=whitney(g)
        trace=number(encode(wall,vertex))
        self.G=scatter(local_mass(L,L,area)/RS,trace,trace,nd,nd)
        # Retain complete transverse currents.
        feeds=[];nstrip=0;ilist=[];jlist=[];tc=[];rm=[]
        for r,tri in enumerate(m['foil']):
            tri=np.sort(tri,axis=1)
            v,w,c=m['v'][r],m['w'][r],m['ctr'][r]
            s=x[tri];area,g=gradients(s);L=whitney(g)
            dof,feed,F=strip_basis(s,v,w,c,self.half,int(m['ns']),int(m['nw']))
            ilist.append(number(encode(tri,vertex)))
            jlist.append(np.where(dof>=0,dof+nstrip,-1))
            tc.append(local_mass(L,F,area))
            rm.append(local_mass(F,F,area)*RS)
            feeds.append(feed)
            nstrip+=len(feed)
        si=np.vstack(ilist);sj=np.vstack(jlist)
        self.T=scatter(np.vstack(tc),si,sj,nd,nstrip)
        self.R=scatter(np.vstack(rm),sj,sj,nstrip,nstrip)
        self.B=sp.block_diag([sp.coo_matrix(v[:,None]) for v in feeds]).toarray()
        self.nstrip=nstrip
        self.rhs=np.vstack((np.zeros((nd,12)), -self.B)).astype(complex)
        self.build_time=timer(t)
        self.permutation=None

    def chi(self,x):
        return np.r_[np.zeros(self.first),x[self.cell]]
    def assemble(self,f,x):
        k=2*np.pi*f/3000.
        q=1j*k/ETA
        if np.all(x==0.):dM=0
        else:
            idx=self.ix[self.first:]
            dM=scatter(self.localM[self.first:]*x[self.cell,None,None],idx,idx,self.nd,self.nd)
        A=self.K/(1j*k*ETA)+self.G+q*(self.M+dM)
        D=sp.bmat([[A,-self.T],[-self.T.T,-self.R]],format='csc')
        D.sort_indices()
        return D

    def solve(self,f,x,order='metis'):
        t=start()
        D=self.assemble(f,x)
        t1=start()
        if order=='metis':
            if self.permutation is None:
                import pymetis
                graph=D.astype(bool);graph.setdiag(False);graph.eliminate_zeros()
                graph=graph.maximum(graph.T).tocsr();graph.sort_indices()
                perm,invperm=pymetis.nested_dissection(pymetis.CSRAdjacency(graph.indptr,graph.indices),options=pymetis.Options(seed=154))
                self.permutation=np.array(perm,dtype=np.int32)
            p=self.permutation
            F=D[p][:,p].tocsc()
            F.sort_indices()
        else:p=slice(None);F=D
        t2=start()
        lu=splu(F,permc_spec='NATURAL' if order=='metis' else order,
                  diag_pivot_thresh=0.,options={'SymmetricMode':True})
        t3=start()
        def apply(b):
            y=np.empty_like(b)
            y[p]=lu.solve(np.asfortranarray(b[p]))
            return y
        sol=apply(self.rhs)
        for _ in range(2):
            residual=self.rhs-D@sol
            if norm(residual)<1.e-11*norm(self.rhs):break
            sol+=apply(residual)
        Y=self.B.T@sol[self.nd:]
        zz=inv(Y)
        full=sol@zz
        E=full[:self.nd];j=full[self.nd:]
        fac=2 if self.half else 1
        z=fac*zz
        energy=fac*(E.conj().T@(self.G@E)+j.conj().T@(self.R@j))
        details=dict(system=D.shape[0],nd=self.nd,nstrip=self.nstrip,nnz=D.nnz,
              nnz_lu=lu.nnz,assemble_s=t1[0]-t[0],ordering_s=t2[0]-t1[0],lu_s=t3[0]-t2[0],
              solve_s=time.perf_counter()-t3[0],method=order,
              residual=rel(D@sol,self.rhs),current_residual=rel(self.B.T@j,np.eye(12)),
              unit_current_residual=rel(D@full,self.rhs@zz),reciprocity=rel(z,z.T),
              real_min=eigvalsh((z+z.conj().T)/2)[0],energy_error=rel(energy,(z+z.conj().T)/2),
              **{'solver_'+k:v for k,v in timer(t).items()})
        return z,E,j,details

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('arm');p.add_argument('lvl');p.add_argument('freq',type=int)
    p.add_argument('--order',default='metis')
    a=p.parse_args()
    system=System(a.arm,a.lvl)
    print('assembled',system.nd,system.nstrip,system.build_time,flush=True)
    z,e,j,info=system.solve(a.freq,np.zeros(512),order=a.order)
    print(np.diag(z));print(info)
