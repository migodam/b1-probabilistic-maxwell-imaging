"""Tight-support Galerkin direct solver. No geometry or observed wave is needed for the test."""
import sys, pathlib
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'synthetic'))
from vie import *
HERE=pathlib.Path(__file__).resolve().parent
ART=ROOT/'synthetic2'
class Compact(Grid):
    def __init__(self,n,forecast=False):
        super().__init__(n,FREQUENCIES if forecast else FIT_FREQS,held=forecast,fine=True)
        self.stencils=tensor(np.stack([f._stencil for f in self.fixtures]),t.complex64).flatten(2)
        self.sites=t.cartesian_prod(*[t.arange(n,device=DEVICENAME,dtype=t.int32)]*3)
        self.q=(self.sites.float()+.5)/n-.5
        self.total=0
    def on_support(self,idx):
        xyz=self.sites[idx]
        # Avoid a 3-component array of voxel pair offsets on the full grid.
        offset=0
        for coord in xyz.unbind(1):
            offset=offset*self.p+(coord[:,None]-coord[None,:])%self.p
        return offset
    def square(self,offset,i):
        a,b,c,d,e,f=self.stencils[i][:,offset]
        return t.cat([t.cat(v,dim=1) for v in ((a,b,c),(b,d,e),(c,e,f))])
    def fields(self,x,nf,warm=None,tol=9.9e-6,limit=None,force=None):
        x=x.ravel()
        ids=t.nonzero(x>0).ravel()
        dof=t.cat([ids+k*self.size for k in range(3)])
        start=self.mvp
        b=self.b[:nf]
        j=t.zeros_like(b)
        off=self.on_support(ids)
        chi=self.alpha[:nf]*x.repeat(3)[None,None]
        def solve(i,dtype):
            A=self.square(off,i).to(dtype)
            A.mul_(-chi[i,0,dof].to(dtype))
            A.diagonal().add_(1)
            rhs=b[i,:,dof].mT.to(dtype).contiguous()
            lu,piv,info=t.linalg.lu_factor_ex(A)
            sol=t.linalg.lu_solve(lu,piv,rhs)
            sol=sol+t.linalg.lu_solve(lu,piv,rhs-A@sol)
            j[i,:,dof]=(sol.mT*chi[i,0,dof]).to(j.dtype)
        if len(ids):
            for i in range(nf):solve(i,t.complex64)
        self.total+=nf
        e=b+self.green(j)
        rel=t.linalg.vector_norm(e-b-self.green(e*chi),dim=-1)/self.normb[:nf,:,0]
        kind='compact'
        if not bool((rel<=tol).all()):
            for i in np.flatnonzero(arr(~(rel<=tol).all(1))):
                solve(int(i),t.complex128)
                # Reevaluate a single frequency with double precision convolution.
                self.kernel=self.kernel.to(t.complex128)
                ee=b[i:i+1].to(t.complex128)+self.green(j[i:i+1].to(t.complex128),start=int(i))
                e[i]=ee[0].to(b.dtype)
                rr=e[i:i+1]-b[i:i+1]-self.green(chi[i:i+1].to(t.complex128)*e[i:i+1],start=int(i))
                rel[i]=t.linalg.vector_norm(rr[0],dim=-1)/self.normb[i,:,0]
                self.kernel=self.kernel.to(t.complex64)
                kind+='+128'
        rc=arr(rel)
        if not np.all(rc<=tol):raise ArithmeticError(('residual exceeded',float(rc.max())))
        D=arr(self.fa[:nf]*(self.b0[:nf]@(chi*e).mT))
        D[:,:16]=.5*(D[:,:16]+D[:,:16].transpose(0,2,1))
        Z=self.z0[:nf,:,:16]+D
        Q=np.linalg.inv(np.eye(16)+Z[:,:16])
        S=np.eye(16)-2*Q
        return Field(e,S,Z,Q,float(rc.max()),self.mvp-start,kind,rc)

if __name__=='__main__':
    import platform,scipy
    print(t.__version__,np.__version__,scipy.__version__,platform.python_version(),t.cuda.get_device_name())
    print('n radius nz maxresidual secs')
    for n in [12,14,16,18,20,22]:
        g=Compact(n)
        for r in [.18,.18,.25,.29,.34,.38]:
            x=(t.linalg.vector_norm(g.q,dim=1)<r).float()*8.
            start=clock()
            state=g.fields(x,4)
            sync()
            print(n,r,int((x>0).sum()),state.residual,clock()-start,flush=True)
        if n==12:
            ref=Grid(n,fine=True)
            rhs=ref.fields(x,4,force='direct')
            print('check',np.linalg.norm(state.S-rhs.S)/np.linalg.norm(rhs.S))
            del ref
        del g
        t.cuda.empty_cache()
