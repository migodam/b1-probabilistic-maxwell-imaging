"""Batched accelerator backend for the parent frozen vector VIE. No labels."""
from ports import *
import torch
torch.set_num_threads(1)
AX=(-3,-2,-1)
class CUDAFixture(Fixture):
    def __init__(self,n,freq,*,fine,held):
        super().__init__(n,freq,fine=fine,held=held)
        self.device='cuda'
        self.kernel=torch.as_tensor(self._kernel,device=self.device)
        self.full=torch.fft.fftn(torch.as_tensor(self._stencil,dtype=torch.complex128,device=self.device),dim=AX)
        self.blk=torch.as_tensor(self._B,device=self.device)
        self.inc128=torch.as_tensor(self._B128,device=self.device)
    def green(self,fields):
        k=self.kernel if fields.dtype==torch.complex64 else self.full
        z=torch.fft.fftn(fields,s=(self.pad,)*3,dim=AX)
        q=torch.empty_like(z)
        for i,(u,v,w) in enumerate(((0,1,2),(1,3,4),(2,4,5))):
            a=torch.mul(k[u],z[:,0])
            a.addcmul_(k[v],z[:,1])
            a.addcmul_(k[w],z[:,2])
            q[:,i]=a
        self.ledger['green_apply_rhs']+=len(fields)
        return torch.fft.ifftn(q,dim=AX)[...,:self.n,:self.n,:self.n].contiguous()
    @torch.inference_mode()
    def _field_solutions(self,x,source,initial,*,matched=False):
        assert source is self._B and not matched
        self.ledger['forward_solve_rhs']+=len(source)
        b=self.blk
        X=torch.as_tensor((x*self.alpha).reshape(self.shape),device=b.device)
        chi=X.to(b.dtype)
        diag=(1.-complex(self.self_term)*chi).reciprocal()
        def op(u):return u-self.green(u*chi)
        def dot(u,v):return (u.conj()*v).flatten(1).sum(1)
        def norm(u):return torch.linalg.vector_norm(u.flatten(1),dim=1)
        def scale(d):return d.view(-1,1,1,1,1)
        def div(u,v):return u/torch.where(abs(v)>1e-30,v,torch.ones_like(v))
        e=diag*b if initial is None else torch.as_tensor(initial,device=b.device)
        tol=3e-7*norm(b)
        for restart in range(3):
            r=b-op(e)
            shadow=r.clone()
            p=torch.zeros_like(r);v=torch.zeros_like(r)
            active=norm(r)>tol
            alpha=omega=rho=b.new_ones(len(b))
            for step in range(48):
                if step%4==0 and not active.any().item():break
                rn=dot(shadow,r)
                p=r+scale(div(rn,rho)*div(alpha,omega))*(p-scale(omega)*v)
                ph=p*diag
                v=op(ph)
                alpha=div(rn,dot(shadow,v))
                e+=torch.where(scale(active),scale(alpha)*ph,0.)
                s=r-scale(alpha)*v
                active=active&(norm(s)>tol)
                u=op(s*diag)
                omega=div(dot(u,s),dot(u,u))
                e+=torch.where(scale(active),scale(omega)*(s*diag),0.)
                r=torch.where(scale(active),s-scale(omega)*u,0.)
                active=active&(norm(r)>tol)
                rho=rn
            if not active.any().item():break
        def verify(out):
            c=out.to(torch.complex128)
            return (norm(c-self.inc128-self.green(c*X))/norm(self.inc128)).cpu().numpy()
        err=verify(e)
        failed=np.flatnonzero(~np.isfinite(err)|(err>3e-6))
        if len(failed):
            from krylov import repair
            self.ledger['arnoldi_repair_rhs']+=len(failed)
            e=repair(e,b,chi,diag,self.green,failed)
            err=verify(e)
        fields=e.cpu().numpy()
        bad=np.flatnonzero(~np.isfinite(err)|(err>3e-6))
        if len(bad):
            self.ledger['cpu_fallback_rhs']+=len(bad)
            fields[bad],_=super()._field_solutions(x,source[bad],None)
            err=verify(torch.as_tensor(fields,device=b.device))
        return fields,err
