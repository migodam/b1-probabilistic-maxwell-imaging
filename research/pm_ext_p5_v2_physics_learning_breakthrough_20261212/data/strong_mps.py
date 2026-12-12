"""Port-Maxwell MPS VIE, exact support restriction, longer Krylov restart, per-RHS fallback."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import lstsq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'port_maxwell_highres_3d_benchmark_20261211'))
from physics import Fixture
from mps_physics import MPSFixture


def take_cells(x,idx):
    """Index real-imag pairs together for Metal versions lacking complex gather."""
    values=torch.view_as_real(x.contiguous().reshape(len(x),3,-1))
    return torch.view_as_complex(torch.index_select(values,2,idx).contiguous()).unsqueeze(-1).unsqueeze(-1)


def put_cells(x,idx,values):
    a=torch.view_as_real(x.reshape(len(x),3,-1))
    b=torch.view_as_real(values.contiguous().reshape(len(x),3,-1))
    a.index_copy_(2,idx,b)
    return x


class StrongMPSFixture(MPSFixture):
    """Drop-in parent Fixture on Mac. The selected/matched option uses the parent path."""
    def _restart(self,op,diag,rhs,guess,steps):
        # Unrelated right-hand sides keep their own Arnoldi bases. No block-rank assumption.
        batch=len(rhs)
        dim=rhs[0].numel()
        r=rhs-op(guess)
        beta=self._norm(r)
        q=rhs.new_empty((batch,steps+1,dim))
        qh=torch.empty_like(q)
        h=rhs.new_zeros((batch,steps+1,steps))
        q[:,0]=r.reshape(batch,-1)/beta[:,None].clamp_min(1e-30)
        qh[:,0]=q[:,0].conj()
        for j in range(steps):
            self.ledger['batched_gmres_steps']+=1
            vec=op((q[:,j].reshape(rhs.shape))*diag).reshape(batch,dim,1)
            basis=q[:,:j+1]
            dual=qh[:,:j+1]
            proj=dual@vec
            vec=vec-(proj.transpose(1,2)@basis).transpose(1,2)
            fix=dual@vec
            vec=vec-(fix.transpose(1,2)@basis).transpose(1,2)
            h[:,:j+1,j]=(proj+fix)[...,0]
            nv=self._norm(vec)
            h[:,j+1,j]=nv
            q[:,j+1]=vec[...,0]/nv[:,None].clamp_min(1e-30)
            qh[:,j+1]=q[:,j+1].conj()
        hp=h.cpu().numpy().astype(np.complex128)
        b=np.zeros((batch,steps+1),np.complex128)
        b[:,0]=beta.cpu().numpy()
        coeff=np.stack([lstsq(a,t,cond=1e-8,lapack_driver='gelsy')[0] for a,t in zip(hp,b)])
        dx=(self._tensor(coeff)[:,None]@q[:,:-1]).reshape(rhs.shape)
        return guess+diag*dx

    def _repair(self,op,diag,rhs,field,tol):
        # Begin near the original restart, then expand only unconverged columns.
        dim=rhs[0].numel()
        refnorm=self._norm(rhs)
        for step in (48,80,112,144,176,192,192):
            errors=(self._norm(rhs-op(field))/refnorm).cpu().numpy()
            ids=np.flatnonzero((errors>tol)|~np.isfinite(errors))
            if not len(ids):
                break
            if step==48:
                self.ledger['gmres_rhs']+=len(ids)
            steps=min(dim,step)
            self.ledger[f'support_restart_{step}_rhs']+=len(ids)
            # Each of Q and conj(Q) is capped near 64 MiB except for a single very long column.
            batch=max(1,min(6,8_000_000//(dim*(steps+1))))
            for start in range(0,len(ids),batch):
                selection=ids[start:start+batch]
                idx=torch.from_numpy(selection.copy()).to('mps')
                r=rhs.index_select(0,idx)
                old=field.index_select(0,idx)
                trusted=torch.from_numpy(errors[selection]<1.).to('mps')
                old=torch.where(self._weight(trusted),old,r*diag)
                updated=self._restart(op,diag,r,old,steps)
                field.index_copy_(0,idx,updated)
        return field

    @torch.inference_mode()
    def _field_solutions(self,x,source,initial,*,matched=False):
        if matched:
            return super()._field_solutions(x,source,initial,matched=True)
        tic=perf_counter()
        columns=len(source)
        self.ledger['mps_solve_calls']+=1
        self.ledger['forward_solve_rhs']+=columns
        crop,small=self._crop(x)
        kernel=self._mps_full if small is None else self._tensor(small)
        src=self._tensor(source)
        chi=self._tensor((self.alpha*x).reshape((1,1)+self.shape))
        local=chi[crop].contiguous()
        shape=tuple(local.shape[-3:])
        grid=x.reshape(self.shape)
        support=np.flatnonzero(grid[crop[2:]])
        self.ledger['total_support_cells']+=len(support)
        idx=torch.from_numpy(support).to('mps')
        full=torch.from_numpy(np.flatnonzero(x)).to('mps')
        diag=torch.reciprocal(1-np.complex64(self.self_term).item()*local)
        local_diag=take_cells(diag.expand(1,3,*shape).contiguous(),idx)
        local_chi=take_cells(local.expand(1,3,*shape).contiguous(),idx)

        def op(v):
            return v-self._gpu_green(local*v,kernel)

        def compressed(u):
            scatter=u.new_zeros((len(u),3,*shape))
            put_cells(scatter,idx,local_chi*u)
            return u-take_cells(self._gpu_green(scatter,kernel),idx)

        output=np.empty_like(source)
        batch=min(columns,max(2,1_300_000//int(np.prod(kernel.shape[1:]))))
        for start in range(0,columns,batch):
            section=slice(start,min(columns,start+batch))
            region=(section,)+crop[1:]
            rhs=src[region].contiguous()
            seed=None if initial is None else self._tensor(initial[region])
            candidate=self._mps_bicgstab(op,diag,rhs,seed)
            # Restriction is to the support of the *current iterate*, never a geometric prior.
            restricted=take_cells(candidate,idx)
            restricted=self._repair(compressed,local_diag,take_cells(rhs,idx),restricted,1.6e-6)
            for b in range(0,len(restricted),8):
                r=restricted[b:b+8]
                subset=slice(start+b,start+b+len(r))
                scat=r.new_zeros((len(r),3)+self.shape)
                put_cells(scat,full,local_chi*r)
                physical=(src[subset]+self._gpu_green(scat,self._mps_full)).contiguous()
                put_cells(physical,full,r)
                output[subset]=physical.cpu().numpy()
        torch.mps.synchronize()
        self.ledger['mps_resident_wall_s']+=perf_counter()-tic
        self.ledger['mps_driver_bytes_sampled']=max(
            self.ledger['mps_driver_bytes_sampled'],torch.mps.driver_allocated_memory())
        err=self._cpu_original(x,source,output,False)
        bad=np.flatnonzero(~np.isfinite(err)|(err>3.e-6))
        if len(bad):
            self.ledger['cpu_fallback_rhs']+=len(bad)
            repaired,_=Fixture._field_solutions(self,x,source[bad],None)
            output[bad]=repaired
            err[bad]=self._cpu_original(x,source[bad],repaired,False)
        self.ledger['original_audit_calls']+=1
        self.ledger['original_audit_rhs']+=columns
        self.ledger['solve_wall_s']+=perf_counter()-tic
        if not np.isfinite(err).all() or err.max()>1.e-5:
            raise ArithmeticError('Failed original 3D Maxwell equation audit')
        return output,err


class HybridMPSFixture(StrongMPSFixture):
    """Choose the long-restart branch using only current simulation parameters."""
    @torch.inference_mode()
    def _field_solutions(self,x,source,initial,*,matched=False):
        if not matched and self.freq>=3.6 and x.max()>=3. and np.count_nonzero(x)>=1000:
            self.ledger['strong_calls']+=1
            return super()._field_solutions(x,source,initial)
        return MPSFixture._field_solutions(self,x,source,initial,matched=matched)
