"""3-D Yee finite integration, +j omega t, SI units, real power-wave references.
Electric unknowns are edge integrals. Terminals are distributed gap functions.
No network cascade or port reduction is used to generate observations.
"""
from common_em import *
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.constants import epsilon_0,mu_0
from numpy.linalg import norm
import resource,sys
from time import perf_counter,process_time


def rss_mib():
    r=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r/(1024**2 if sys.platform=='darwin' else 1024)


def near(x,v):return np.isclose(x,v,rtol=0,atol=1e-8)


class Yee:
    def __init__(self,grid,geometry):
        self.geometry=geometry;self.grid=grid
        h=np.array(GRIDS[grid],float)
        self.h=h
        start=12. if geometry=='bare' else 0.
        xmax=12. if geometry=='feed' else 24.
        origin=np.array([start,0.,0.])
        dims=np.rint(np.array([xmax-start,12.,4.])/h).astype(int)
        self.origin=origin;self.dims=dims
        labels=[];coords=[];diel=[];size=0
        hs=h*.001
        # An edge tangential to a PEC exterior or metal patch is removed.
        for t in range(3):
            shape=dims+1;shape[t]-=1
            ids=np.indices(shape)
            xyz=origin[:,None,None,None]+ids*h[:,None,None,None]
            xyz[t]+=h[t]*.5
            X,Y,Z=xyz
            pec=np.zeros(tuple(shape),bool)
            for k in range(3):
                if k!=t:pec|=(ids[k]==0)|(ids[k]==dims[k])
            if t!=2:
                strip=(((X>=2)&(X<=11))|((X>=13)&(X<=22)))&(((Y>=3)&(Y<=5))|((Y>=7)&(Y<=9)))
                pec|=near(Z,1)&strip
            if t!=0 and geometry in ('wall','slot'):
                gap=(Y>2)&(Y<10)&(Z>0)&(Z<3) if geometry=='slot' else False
                pec|=near(X,12)&np.logical_not(gap)
            active=~pec
            index=np.full(shape,-1,dtype=np.int32)
            count=int(active.sum())
            index[active]=size+np.arange(count);size+=count
            labels.append(index)
            coords.append(np.stack([q[active] for q in xyz],axis=1))
            # Dual volume fraction of the substrate, including interface edges.
            if t==2:phi=(Z[active]<1.).astype(float)
            else:phi=np.clip((1.-Z[active])/h[2]+.5,0.,1.)
            er=1.+(3.5*(1.-.014j)-1.)*phi
            diel.append(epsilon_0*er*np.prod(hs)/(hs[t]**2))
        self.edges=labels;self.coords=coords;self.n=size
        self.eps=np.concatenate(diel)
        rows=[];cols=[];values=[];reluctance=[];offset=0
        for k in range(3):
            i=(k+1)%3;j=(k+2)%3
            sh=dims.copy();sh[k]+=1
            numbers=offset+np.arange(int(np.prod(sh)),dtype=np.int32).reshape(sh)
            offset+=numbers.size
            for t,along,at,sign in [(i,j,0,1),(j,i,1,1),(i,j,1,-1),(j,i,0,-1)]:
                cut=[slice(None)]*3
                cut[along]=slice(at,at+sh[along])
                col=labels[t][tuple(cut)];mask=col>=0
                rows.append(numbers[mask]);cols.append(col[mask])
                values.append(np.full(int(mask.sum()),float(sign)))
            reluctance.append(np.full(numbers.size,hs[k]**2/(mu_0*np.prod(hs))))
        self.C=sp.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                               shape=(offset,size)).tocsr()
        self.nu=np.concatenate(reluctance)
        self.K=(self.C.T@sp.diags(self.nu)@self.C).tocsc()
        self.pads={};node={'a':2,'bridge':6,'label':8,'p':10,'q':13,'t':21}
        for tag,x in node.items():
            if x>=start and x+1<=xmax:
                self.pads[tag]=np.stack([self.gap(x,y) for y in (4,8)],axis=1)

    def gap(self,x0,y):
        # Average vertical voltage over a fixed 1 mm x 2 mm contact patch.
        h=self.h;shape=self.edges[2].shape
        I,J,K=np.indices(shape)
        x=self.origin[0]+I*h[0];v=J*h[1]
        mask=(x>=x0)&(x<=x0+1)&(v>=y-1)&(v<=y+1)&((K+.5)*h[2]<1.)
        w=np.where(near(x,x0)|near(x,x0+1),.5,1.)*np.where(near(v,y-1)|near(v,y+1),.5,1.)
        w=w/np.sum(w[mask&(K==0)])
        assert np.all(self.edges[2][mask]>=0)
        b=np.zeros(self.n)
        b[self.edges[2][mask]]=-w[mask]
        assert abs(b.sum()*h[2]+1)<1.e-10
        return b

    def base(self,ghz):
        omega=2*np.pi*ghz*1.e9
        self.omega=omega
        self.A=self.K/(1j*omega)+sp.diags((1j*omega)*self.eps,format='csc')
        self.A=self.A.tocsc()

    def solve(self,source,terms):
        """Assemble every state and factor the full edge system. Return both fields."""
        wall=perf_counter();cpu=process_time()
        P=self.pads[source]
        rows=[];cols=[];vals=[]
        for B,Y in [(P,np.eye(2)/ZREF),*terms]:
            q=np.flatnonzero(np.any(B!=0,axis=1))
            T=B[q]@Y@B[q].T
            i,j=np.nonzero(T)
            rows.extend(q[i]);cols.extend(q[j]);vals.extend(T[i,j])
        A=(self.A+sp.coo_matrix((vals,(rows,cols)),shape=self.A.shape)).tocsc()
        A.sum_duplicates();A.sort_indices()
        rhs=2./np.sqrt(ZREF)*P
        t0=perf_counter()
        lu=splu(A,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
        factor=perf_counter()-t0
        X=lu.solve(rhs)
        residual=rhs-A@X
        # Full Maxwell residual, not a port-space residual.
        if norm(residual)>1.e-11*norm(rhs):
            X+=lu.solve(residual)
            residual=rhs-A@X
        S=P.T@X/np.sqrt(ZREF)-np.eye(2)
        watt=np.sum(abs(X)**2*(-self.omega*self.eps.imag)[:,None],axis=0)
        substrate=watt.copy()
        for B,Y in terms:
            v=B.T@X
            watt+=np.real(np.sum(v.conj()*(Y@v),axis=0))
        scatter=np.sum(abs(S)**2,axis=0)
        stats=dict(unknowns=self.n,nnz=A.nnz,nnz_lu=lu.nnz,lu_s=factor,
           residual=norm(residual)/norm(rhs),reciprocity=norm(S-S.T)/norm(S),
           sigma_max=np.linalg.svd(S,compute_uv=False)[0],power_error=np.max(abs(1.-scatter-watt)),
           substrate_min=substrate.min(),substrate_max=substrate.max(),s21_db=20*np.log10(max(abs(S[1,0]),1.e-300)),
           rss_mib=rss_mib(),elapsed_s=perf_counter()-wall,cpu_s=process_time()-cpu)
        if stats['rss_mib']>7600:raise MemoryError('Near C4 memory cap')
        return X,S,stats
