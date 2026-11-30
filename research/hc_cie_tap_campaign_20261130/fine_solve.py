"""Exact fine-grid forward via support-restricted LU and residual refinement."""
from __future__ import annotations

import math
import torch

from gpu_solver import SolveResult,as_tensor


@torch.no_grad()
def refined_support_solve(material,incident,green,*,rtol=1e-8,max_refine=7):
    """Return a qualified original-system solve or an explicit partial result.

    Only exactly zero material cells are eliminated. The factor is complex64;
    all accepted residuals use the original complex128 FFT and right-hand side.
    """
    m=as_tensor(material,device=green.device,dtype=green.real_dtype)
    b=as_tensor(incident,device=green.device,dtype=green.dtype)
    active=m.ne(0).nonzero().flatten()
    count=active.numel()
    limit=3000
    costs=green.counts
    if green.device.type=="cuda":
        free,_=torch.cuda.mem_get_info(green.device)
        limit=min(12000,int(math.sqrt(.22*free/8)))
        cached=torch.cuda.memory_reserved(green.device)-torch.cuda.memory_allocated(green.device)
        if limit<count<=12000 and cached>0:
            torch.cuda.empty_cache()
            costs["fine_allocator_reclaims"]+=1
            free,_=torch.cuda.mem_get_info(green.device)
            limit=min(12000,int(math.sqrt(.22*free/8)))
    if not count or count>limit:
        costs["fine_support_LU_unavailable"]+=1
        costs["fine_support_LU_required_cells"]+=count
        costs["fine_support_LU_dynamic_limit"]+=limit
        return None
    values=m.index_select(0,active)
    ny,nx=green.shape
    h,w=green.pad
    iy,ix=active//nx,active%nx
    small=green.kernel.to(torch.complex64)
    matrices=torch.empty((count,count),dtype=torch.complex64,device=green.device)
    for start in range(0,count,256):
        end=min(start+256,count)
        dy=(iy[start:end,None]-iy[None,:]) % h
        dx=(ix[start:end,None]-ix[None,:]) % w
        matrices[start:end]=(-values[start:end,None]*small[dy,dx]).to(torch.complex64)
    matrices.diagonal().add_(1.)
    lu,piv,info=torch.linalg.lu_factor_ex(matrices)
    costs["LU"]+=1
    costs["fine_support_LU"]+=1
    costs["fine_support_LU_matrix_entries"]+=count**2
    rhs=m[:,None]*b
    denominator=torch.linalg.vector_norm(rhs,dim=0)
    denominator=torch.where(denominator>0.,denominator,1.)
    shape=rhs.shape
    x=torch.zeros(shape,device=green.device,dtype=green.dtype)
    best=x.clone()
    residual=rhs
    best_error=denominator.clone()
    if int(info):
        costs["fine_support_LU_factor_failed"]+=1
        return SolveResult(best,best_error/denominator,best_error,best_error<=0.,False,0,"support_lu_failed")
    for iteration in range(1,max_refine+2):
        delta=torch.linalg.lu_solve(lu,piv,residual.index_select(0,active).to(torch.complex64)).to(green.dtype)
        costs["fine_support_LU_RHS"]+=shape[1]
        x.index_add_(0,active,delta)
        residual=rhs-(x-m[:,None]*green.apply(x))
        error=torch.linalg.vector_norm(residual,dim=0)
        costs["fine_original_state_checks"]+=shape[1]
        take=torch.isfinite(error)&(error<best_error)
        best=torch.where(take,x,best)
        previous=best_error
        best_error=torch.where(take,error,best_error)
        if bool((best_error<=rtol*denominator).all()) or not bool((best_error<previous).any()):
            break
    qualified=(best_error<=rtol*denominator)
    success=bool(qualified.all())
    costs["fine_support_LU_refinements"]+=iteration-1
    if not success:
        costs["fine_support_LU_unqualified"]+=1
    return SolveResult(best,best_error/denominator,best_error,qualified,success,iteration,
                       "support_lu_complex64_refined")
