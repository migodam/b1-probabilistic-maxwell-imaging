"""Core LU preconditioner with the full material retained in the true equation."""
from __future__ import annotations

import torch


class CorePreconditioner:
    """Apply (I-X_core G)^(-1) and its Hermitian adjoint by block elimination."""

    def __init__(self,green,material,core,factor_dtype=torch.complex64):
        self.green=green
        self.counts=green.counts
        self.core=core
        self.weights=material.index_select(0,core)
        self.factor_dtype=factor_dtype
        nx=green.shape[1]
        core_y,core_x=core//nx,core%nx
        ncore=core.numel()
        green_lags=green.kernel.to(factor_dtype)
        matrix=torch.empty((ncore,ncore),dtype=factor_dtype,device=green.device)
        for start in range(0,ncore,128):
            rows=slice(start,start+128)
            dy=(core_y[rows,None]-core_y[None,:])%green.pad[0]
            dx=(core_x[rows,None]-core_x[None,:])%green.pad[1]
            matrix[rows]=-self.weights[rows,None]*green_lags[dy,dx]
        matrix.diagonal().add_(1.)
        self.lu,self.pivots,info=torch.linalg.lu_factor_ex(matrix)
        self.ready=int(info)==0
        self.counts["LU"]+=1
        self.counts["halo_core_LU"]+=1
        self.counts["halo_core_LU_matrix_entries"]+=matrix.numel()

    def apply(self,value,*,adjoint=False):
        rhs=value.index_select(0,self.core)
        if not adjoint:
            halo=value.clone()
            halo.index_fill_(0,self.core,0.)
            rhs+=self.weights[:,None]*self.green.apply(halo).index_select(0,self.core)
        core=torch.linalg.lu_solve(self.lu,self.pivots,rhs.to(self.factor_dtype),
                                  adjoint=adjoint).to(value.dtype)
        value=value.clone()
        if adjoint:
            weighted=torch.zeros_like(value)
            weighted.index_copy_(0,self.core,self.weights[:,None]*core)
            value+=self.green.adjoint(weighted)
        value.index_copy_(0,self.core,core)
        self.counts["halo_core_LU_RHS"]+=rhs.shape[1]
        return value


def core_preconditioner(green,material,*,cap=3072):
    if green.device.type=="cuda":
        free,_=torch.cuda.mem_get_info(green.device)
        cap=min(cap,int((.14*free/8)**.5))
    if cap<1:
        return None
    upper=float(green.spectrum.abs().max())
    if upper<=0.:
        return None
    threshold=max(.25/upper,.05*float(material.abs().max()))
    scores=material.abs()
    index=(scores>threshold).nonzero().flatten()
    if index.numel()>cap:
        index=torch.topk(scores,cap,sorted=False).indices
    if not index.numel():
        return None
    result=CorePreconditioner(green,material,index)
    return result if result.ready else None
