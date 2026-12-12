"""Simultaneous RHS block Arnoldi for high-Q fine-grid systems.

Right diagonal scaling, exact support restriction and full-domain certification.
Shared Krylov basis, double orthogonalization and incremental QR of block
Hessenberg matrix. One CPU thread. Linear retries are visible in the ledger.
"""
import fine
from fine import *
from scipy.linalg import solve_triangular, qr
from scipy.linalg.blas import cgemm
from scipy.fft import fftn

def norm(v):
    return np.sqrt(np.einsum("ij,ij->j",v.conj(),v).real)

def arnoldi(action, b, restart, target):
    dim, nrhs=b.shape
    # V is column-major so prior columns do not need to be duplicated.
    V=np.empty((dim,(restart+1)*nrhs),dtype=np.complex64,order="F")
    R=np.zeros((restart*nrhs,restart*nrhs),dtype=np.complex128)
    g=np.zeros(((restart+1)*nrhs,nrhs),dtype=np.complex128)
    V[:,:nrhs],g[:nrhs]=qr(b,mode="economic",check_finite=False)
    Q=[]
    for it in range(restart):
        u=it*nrhs
        v=u+nrhs
        w=v+nrhs
        Z=np.asfortranarray(action(V[:,u:v]),dtype=np.complex64)
        H=np.zeros((w,nrhs),dtype=np.complex128)
        basis=V[:,:v]
        for _ in range(2):
            C=cgemm(1,basis,Z,trans_a=2)
            Z=cgemm(-1,basis,C,beta=1,c=Z,overwrite_c=1)
            H[:v]+=C
        V[:,v:w],H[v:w]=qr(Z,mode="economic",check_finite=False,overwrite_a=True)
        for j,q in enumerate(Q):
            sl=slice(j*nrhs,(j+2)*nrhs)
            H[sl]=q@H[sl]
        q,r=qr(H[u:w],mode="full",check_finite=False)
        Q.append(q.conj().T)
        H[u:w]=r
        R[:v,u:v]=H[:v]
        g[u:w]=Q[-1]@g[u:w]
        estimate=float((norm(g[v:w])/target).max())
        if (it+1)%12==0 or estimate<1:
            print("block",it+1,"estimated / target",f"{estimate:.3g}",flush=True)
        if estimate<1: break
    coeff=solve_triangular(R[:v,:v],g[:v],check_finite=False)
    return V[:,:v]@coeff.astype(np.complex64), it+1


class BlockFixture(Fixture):
    restart_override = None
    def _field_solutions(self,x,source,initial,*,matched=False):
        assert not matched and initial is None
        start=perf_counter()
        crop,kernel=self._crop(x)
        cols=len(source)
        self.ledger["forward_solve_rhs"]+=cols
        shape=source[crop].shape
        chi=(self.alpha*x).reshape((1,1)+self.shape)[crop].astype(np.complex64)
        loc=np.flatnonzero(chi)
        ids=(loc[None]+chi.size*np.arange(3)[:,None]).ravel()
        diag=np.tile(1/(1-np.complex64(self.self_term)*chi.ravel()[loc]),3)[:,None]
        b=np.asfortranarray(source[crop].reshape(cols,-1)[:,ids].T)
        v=np.zeros(shape,dtype=np.complex64)
        x0=np.zeros_like(b)
        fullnorm=self._norms(source)
        batch=max(1,min(cols,240000//(self.pad**3 if kernel is None else np.prod(kernel.shape[-3:]))))
        def A(z):
            v.reshape(cols,-1)[:,ids]=z.T
            Az=np.empty_like(z)
            for first in range(0,cols,batch):
                sl=slice(first,first+batch)
                F=self._apply_green(chi*v[sl],kernel=kernel)
                Az[:,sl]=z[:,sl]-F.reshape(len(F),-1)[:,ids].T
            return Az
        restart=min(96,(34_000_000 if self.n==32 else 15_000_000)//b.size)
        if self.restart_override is not None:
            restart = int(self.restart_override)
        self.ledger["block_restart"]=restart
        self.ledger["block_width"]=cols
        self.ledger["active_dim"]=int(len(ids))
        # Any defect left by the active solve is checked on the whole grid.
        for outer in range(9):
            r=b-A(x0)
            error=norm(r)/fullnorm
            print("support",self.n,self.freq,outer,"residual",error.max(),flush=True)
            if error.max()<1.7e-6: break
            self.ledger["block_restarts"]+=1
            dz,steps=arnoldi(lambda z:A(z*diag),r,restart,fullnorm*7e-7)
            self.ledger["block_iterations"]+=steps
            x0+=dz*diag
        # Extend the computed polarization to exterior cells, then audit using
        # c128 convolutions with the original full-grid stencil.
        chi_full=(self.alpha*x).reshape(self.shape)
        exact=fftn(self._stencil.astype(np.complex128),axes=(-3,-2,-1),workers=1)
        X=np.zeros_like(source)
        full_ids=np.flatnonzero(x)
        all_ids=(full_ids[None]+x.size*np.arange(3)[:,None]).ravel()
        X.reshape(cols,-1)[:,all_ids]=x0.T
        fields=np.zeros_like(source)
        residuals=[]
        for i in range(0,cols,self.batch):
            sl=slice(i,i+self.batch)
            E=source[sl]+self._apply_green(X[sl]*chi_full,kernel=exact)
            fields[sl]=E
            F=fields[sl].reshape(len(E),-1)
            F[:,all_ids]=x0[:,sl].T
            residuals.extend(self._norms(fields[sl]-E)/fullnorm[sl])
        residuals=np.array(residuals)
        self.ledger["original_audit_calls"]+=1
        self.ledger["original_audit_rhs"]+=cols
        self.ledger["block_cpu_c128_rhs"]+=cols
        self.ledger["solve_wall_s"]+=perf_counter()-start
        if not np.isfinite(residuals).all() or residuals.max()>3e-6:
            raise ArithmeticError(f"block rejected {residuals.max()}")
        return fields,residuals

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("n",type=int,choices=[24,32])
    parser.add_argument("parent",choices=PARENTS)
    parser.add_argument("frequencies",nargs="+",type=float,choices=FREQUENCIES)
    parser.add_argument("--dest",type=Path,default=OUTPUT)
    parser.add_argument("--source",type=Path,default=INPUT)
    args=parser.parse_args()
    run=args.dest if args.n==24 else args.dest/"ref32"
    if not (run/"legal/design.npz").exists():
        run=prepare(args.source,args.dest,args.n)
    fine.CheckedFixture=BlockFixture
    for freq in args.frequencies:
        try:
            solve_one(run,args.n,args.parent,freq)
        except ArithmeticError as e:
            print("Rejected",args.n,args.parent,freq,str(e),flush=True)
    if all((run/"checkpoints"/f"{args.parent}_high_{f:.2f}.npz").exists() for f in FREQUENCIES):
        generate(run,args.n,args.parent)
