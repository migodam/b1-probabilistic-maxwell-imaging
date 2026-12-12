"""Restricted Arnoldi retry for strongly scattering volumes. Used only after an explicit residual failure."""
import numpy as np
import torch
@torch.inference_mode()
def repair(field,source,chi,diag,green,bad):
    # The electric field away from support does not affect the polarization.
    size=source[0].numel()
    mask=torch.nonzero((chi!=0).expand(3,-1,-1,-1).reshape(-1)).flatten()
    z=chi.expand(3,-1,-1,-1).reshape(-1)[mask]
    m=diag.expand(3,-1,-1,-1).reshape(-1)[mask]
    width=len(mask)
    restart=min(width,112)
    batch=max(1,min(10,int(40_000_000/max(1,width*(restart+1)))))
    def norm(v):return torch.linalg.vector_norm(v,dim=1)
    for t in range(0,len(bad),batch):
        ix=torch.as_tensor(bad[t:t+batch],device=source.device)
        rhs=source[ix]
        def scatter(v):
            q=rhs.new_zeros((len(ix),size))
            q[:,mask]=v*z
            return green(q.view_as(rhs))
        def active(v):return v.reshape(len(ix),-1)[:,mask]
        def op(v):return v-active(scatter(v))
        b=active(rhs)
        targets=6.e-7*norm(rhs.reshape(len(ix),-1))
        u=active(field[ix])
        use=(norm(b-op(u))<=norm(b))
        u=torch.where(use[:,None],u,b*m)
        basis=rhs.new_empty((len(ix),restart+1,width))
        for cycle in range(5):
            r=b-op(u)
            beta=norm(r)
            needs=beta>targets
            if not needs.any().item():break
            basis[:,0]=r/beta[:,None].clamp_min(1.e-30)
            h=rhs.new_zeros((len(ix),restart+1,restart))
            for j in range(restart):
                v=op(basis[:,j]*m)
                B=basis[:,:j+1,:]
                for k in range(2):
                    c=torch.bmm(B.conj(),v.unsqueeze(2))
                    h[:,:j+1,j]+=c.squeeze(2)
                    v-=torch.bmm(c.transpose(1,2),B).squeeze(1)
                ell=norm(v)
                h[:,j+1,j]=ell
                basis[:,j+1]=v/ell[:,None].clamp_min(1.e-30)
            v=np.zeros((len(ix),restart),np.complex64)
            for col,(a,s) in enumerate(zip(h.cpu().numpy(),beta.cpu().numpy())):
                if not bool(needs[col]):continue
                g=np.zeros(restart+1,np.complex128);g[0]=s
                v[col]=np.linalg.lstsq(a.astype(np.complex128),g,rcond=1e-9)[0]
            u+=torch.bmm(torch.as_tensor(v,device=rhs.device).unsqueeze(1),basis[:,:-1]).squeeze(1)*m
        out=(rhs+scatter(u)).reshape(len(ix),-1)
        out[:,mask]=u
        field[ix]=out.view_as(rhs)
    return field
