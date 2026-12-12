"""CUDA companion to P5's batched fine.py, with exact support crop and full-volume FP64 check."""
import time
import numpy as np
import torch
from physics import Fixture

AX=(-3,-2,-1)


class Grid(Fixture):
    def __init__(self,f):
        super().__init__(24,f,fine=True,held=True)
        self.full=torch.as_tensor(self._kernel,device='cuda')
        self.audit=torch.fft.fftn(torch.as_tensor(self._stencil,dtype=torch.complex128,device='cuda'),dim=AX)

    def green(self,fields,kernel):
        z=torch.fft.fftn(fields,s=kernel.shape[1:],dim=AX)
        t=torch.empty_like(z)
        for i,(u,v,w) in enumerate(((0,1,2),(1,3,4),(2,4,5))):
            t[:,i]=kernel[u]*z[:,0]+kernel[v]*z[:,1]+kernel[w]*z[:,2]
        self.ledger['cuda_rhs' if fields.dtype==torch.complex64 else 'audit_c128_rhs']+=len(fields)
        n,m,p=fields.shape[-3:]
        return torch.fft.ifftn(t,dim=AX)[...,:n,:m,:p].contiguous()

    def gmres(self,rhs,field,diag,op,norm,col):
        # Twice reorthogonalized per-column Arnoldi. Compute the tiny LS problem in fp64.
        cols=len(rhs)
        restart=80
        bound=7.e-7*norm(rhs)
        for _ in range(8):
            r=rhs-op(field)
            beta=norm(r)
            if torch.all(beta<bound).item(): break
            q=torch.empty((cols,restart+1,rhs[0].numel()),dtype=rhs.dtype,device=rhs.device)
            q[:,0]=r.flatten(1)/beta.clamp_min(1.e-25)[:,None]
            h=rhs.new_zeros(cols,restart+1,restart)
            for j in range(restart):
                self.ledger['cuda_gmres_steps']+=1
                v=op(diag*q[:,j].reshape_as(rhs)).flatten(1).unsqueeze(-1)
                current=q[:,:j+1]
                for _ in range(2):
                    a=current.conj()@v
                    v=v-current.transpose(-1,-2)@a
                    h[:,:j+1,j]+=a[...,0]
                length=norm(v)
                h[:,j+1,j]=length
                q[:,j+1]=v[...,0]/length.clamp_min(1.e-25)[:,None]
            host=h.cpu().numpy().astype(np.complex128)
            tgt=np.zeros((cols,restart+1),np.complex128)
            tgt[:,0]=beta.cpu().numpy()
            coeff=np.stack([np.linalg.lstsq(hh,b,rcond=1e-8)[0] for hh,b in zip(host,tgt)])
            dx=torch.as_tensor(coeff,dtype=field.dtype,device=rhs.device).unsqueeze(1)@q[:,:-1]
            field=field+diag*dx.reshape_as(field)
            del q,current
        return field

    @torch.inference_mode()
    def _field_solutions(self,x,source,initial,*,matched=False):
        assert not matched and initial is None
        start=time.perf_counter()
        self.ledger['forward_solve_rhs']+=len(source)
        crop,small=self._crop(x)
        kernel=self.full if small is None else torch.as_tensor(small,device='cuda')
        src=torch.as_tensor(source,device='cuda')
        rhs=src[crop].contiguous()
        chi128=torch.as_tensor((self.alpha*x).reshape((1,1)+self.shape),device='cuda')
        chi=chi128[crop].to(rhs.dtype).contiguous()
        diag=1/(1-complex(self.self_term)*chi)
        def op(v):return v-self.green(v*chi,kernel)
        def dot(a,b):return (a.conj()*b).flatten(1).sum(1)
        def norm(v):return torch.linalg.vector_norm(v.flatten(1),dim=1)
        def div(a,b):return a/torch.where(abs(b)>1e-30,b,torch.ones_like(b))
        def col(t):return t[:,None,None,None,None]
        field=rhs*diag
        bound=4.e-7*norm(rhs)
        r=rhs-op(field)
        active=norm(r)>bound
        shadow=r.clone()
        p=torch.zeros_like(r)
        v=torch.zeros_like(r)
        rho=alpha=omega=rhs.new_ones(len(rhs))
        for j in range(48):
            if j%4==0 and not active.any().item():break
            self.ledger['cuda_bicg_iters']+=1
            new=dot(shadow,r)
            beta=div(new,rho)*div(alpha,omega)
            p=r+col(beta)*(p-col(omega)*v)
            ph=p*diag
            v=op(ph)
            alpha=div(new,dot(shadow,v))
            field+=torch.where(col(active),col(alpha)*ph,0.)
            s=r-col(alpha)*v
            active=active & (norm(s)>bound)
            sh=s*diag
            u=op(sh)
            omega=div(dot(u,s),dot(u,u))
            field+=torch.where(col(active),col(omega)*sh,0.)
            r=torch.where(col(active),s-col(omega)*u,0.)
            active=active & (norm(r)>bound)
            rho=new
        errors=norm(rhs-op(field))/norm(rhs)
        bad=((errors>2.e-6)|~torch.isfinite(errors)).nonzero().flatten()
        if len(bad):
            self.ledger['cuda_repair_rhs']+=len(bad)
            guess=torch.where(col(errors[bad]<1),field[bad],rhs[bad]*diag)
            field[bad]=self.gmres(rhs[bad],guess,diag,op,norm,col)
        if small is not None:
            z=torch.zeros_like(src)
            z[crop]=field
            out=src+self.green(z*chi128.to(src.dtype),self.full)
            out[crop]=field
        else:
            out=field
        torch.cuda.synchronize()
        self.ledger['cuda_solve_s']+=time.perf_counter()-start
        start=time.perf_counter()
        # Full non-cropped unshifted equation. Original double-precision incident field.
        inc=torch.as_tensor(self._B128,device='cuda')
        check=out.to(torch.complex128)
        error=(norm(check-self.green(check*chi128,self.audit)-inc)/norm(inc)).cpu().numpy()
        fields=out.cpu().numpy()
        self.ledger['cuda_fp64_audit_s']+=time.perf_counter()-start
        bad=np.flatnonzero(~np.isfinite(error)|(error>3e-6))
        if len(bad):
            self.ledger['cpu_fallback_rhs']+=len(bad)
            fields[bad],_=super()._field_solutions(x,source[bad],None)
            check=torch.as_tensor(fields,dtype=torch.complex128,device='cuda')
            error=(norm(check-self.green(check*chi128,self.audit)-inc)/norm(inc)).cpu().numpy()
        return fields,error
