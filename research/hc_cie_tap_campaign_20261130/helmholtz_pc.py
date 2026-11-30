"""Shifted finite-difference Helmholtz used solely as an inverse preconditioner."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import jv
import torch


class SparseHelmholtz:
    """Right preconditioner L0 Lm^-1 and its matching Hermitian adjoint."""
    def __init__(self,green,material,k,side_length,radius,*,order=4):
        self.green=green
        self.counts=green.counts
        ny,nx=green.shape
        dx,dy=side_length/nx,side_length/ny
        def stencil(n,h):
            diagonal=-2*np.ones(n)
            diagonal[[0,-1]]=-1.
            second=sparse.diags((np.ones(n-1),diagonal,np.ones(n-1)),
                                (-1,0,1),format="csc")/h**2
            return second-(h**2/12)*(second@second) if order==4 else second
        lap=sparse.kronsum(stencil(nx,dx),stencil(ny,dy),format="csc")
        shift=(k+1j/side_length)**2
        impedance=np.zeros((ny,nx))
        impedance[[0,-1],:]+=k/dy
        impedance[:,[0,-1]]+=k/dx
        self.background=(lap+sparse.diags(shift+1j*impedance.reshape(-1),format="csc")).tocsc()
        self.background_adjoint=self.background.getH().tocsr()
        ka=k*radius
        cell_factor=(np.pi*radius**2/(dx*dy))*(2*jv(1,ka)/ka if ka else 1.)
        perturbation=(cell_factor*k**2)*material.detach().cpu().double().numpy()
        self.counts["helmholtz_factor_attempts"]+=1
        self.factor=splu((self.background+sparse.diags(perturbation,format="csc")).tocsc())
        self.counts["LU"]+=1
        self.counts["helmholtz_sparse_LU"]+=1
        self.counts[f"helmholtz_order_{order}_LU"]+=1
        self.counts["helmholtz_sparse_LU_nonzeros"]+=self.factor.L.nnz+self.factor.U.nnz

    def apply(self,value,*,adjoint=False):
        host=value.detach().resolve_conj().cpu().numpy().astype(np.complex128,copy=False)
        if adjoint:
            solved=self.factor.solve(self.background_adjoint@host,trans="H")
        else:
            solved=self.background@self.factor.solve(host)
        self.counts["helmholtz_sparse_LU_RHS"]+=value.shape[1]
        self.counts["helmholtz_preconditioner_transfer_bytes"]+=2*value.numel()*value.element_size()
        return torch.as_tensor(solved,device=value.device,dtype=value.dtype)


def make_preconditioner(green,material,parameters):
    try:
        return SparseHelmholtz(green,material,*parameters)
    except RuntimeError:
        green.counts["helmholtz_factor_failures"]+=1
        return None
