"""GPU port of the archived R12 field/current Douglas–Rachford projections."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from scipy import linalg
from scipy.optimize import brentq
from scipy.special import gammaincinv
import torch

from gpu_solver import PhysicalSolveError
from physics_avl_cie import Budget,PhysicalContext


DR_ARMS=("repair_dr_control","repair_dr_tail","repair_dr_warm")


def source_groups(case):
    groups={}
    for index,mask in enumerate(case.mask.T):
        if np.any(mask):
            groups.setdefault(mask.tobytes(),[]).append(index)
    return [(np.flatnonzero(case.mask[:,isrc[0]]),np.asarray(isrc)) for isrc in groups.values()]


def noise_radius(case,counts):
    variance_samples=0
    power=0.
    for receive,source in source_groups(case):
        u,s,_=linalg.svd(case.S[receive],full_matrices=True,check_finite=False)
        cutoff=np.finfo(float).eps**.25*s[0]
        rank=int(np.count_nonzero(s>cutoff))
        coordinates=u[:,rank:].conj().T@case.Y[np.ix_(receive,source)]
        variance_samples+=coordinates.size
        power+=float(np.vdot(coordinates,coordinates).real)
        counts["DR_noise_SVD"]+=1
    if variance_samples==0 or power<=0:
        raise ValueError("No public receiver tail supplies a positive noise radius")
    sigma=(power/variance_samples)**.5
    return sigma*gammaincinv(int(case.mask.sum()),.99)**.5,{"sigma":sigma,"coefficients":variance_samples}


@dataclass
class ReceiverBlock:
    columns: torch.Tensor
    matrix: torch.Tensor
    target: torch.Tensor
    spectral_vectors_h: torch.Tensor
    lifted_vectors: torch.Tensor
    eigenvalues: np.ndarray
    positive: np.ndarray


class FieldCurrentProjection:
    """Same fixed metric, joint noise ball, and scalar shared box as R12."""
    def __init__(self,context,radius,scale=6.):
        self.context=context
        self.counts=context.counts
        self.scale=scale
        self.radius=float(radius)
        self.lower=context.case.lower
        self.upper=context.case.upper
        self.incident=context.B
        self.propagation=scale*context.green0.dense()
        self.propagation_h=self.propagation.mH.contiguous()
        h=self.propagation_h@self.propagation
        h.diagonal().add_(1.)
        self.factor=torch.linalg.cholesky(h)
        self.counts["DR_Cholesky"]+=1
        self.blocks=[]
        self.eigenvalues=[]
        self.floor=0.
        dtype,device=context.dtype,context.device
        for receive,source in source_groups(context.case):
            cols=torch.as_tensor(source,device=device)
            t=scale*torch.as_tensor(context.case.S[receive].copy(),dtype=dtype,device=device)
            y=torch.as_tensor(context.case.Y[np.ix_(receive,source)].copy(),dtype=dtype,device=device)
            whitened=torch.linalg.solve_triangular(self.factor,t.mH.contiguous(),upper=False).mH
            u,s,vh=torch.linalg.svd(whitened,full_matrices=t.shape[0]>t.shape[1])
            e=s.new_zeros(t.shape[0])
            e[:len(s)]=s.square()
            eigenvalues=e.detach().cpu().double().numpy()
            tolerance=32*torch.finfo(e.dtype).eps*max(t.shape)*float(s[0])
            positive=np.sqrt(eigenvalues)>tolerance
            sel=torch.as_tensor(np.flatnonzero(positive),device=device)
            off=torch.as_tensor(np.flatnonzero(~positive),device=device)
            self.floor+=float((u.index_select(1,off).mH@y).abs().square().sum())
            self.eigenvalues.extend(eigenvalues[positive].tolist())
            basis=vh.mH.index_select(1,sel)*s.index_select(0,sel)
            lifted=torch.linalg.solve_triangular(self.factor.mH,basis,upper=True)
            self.blocks.append(ReceiverBlock(cols,t,y,u.index_select(1,sel).mH.contiguous(),
                                               lifted,eigenvalues,positive))
            self.counts["DR_whitened_port_SVD"]+=1
            self.counts["DR_Cholesky_setup_RHS"]+=len(receive)
        self.eigenvalues=np.asarray(self.eigenvalues)
        if self.floor>=self.radius**2 or not len(self.eigenvalues):
            raise ValueError(f"Fixed receiver map cannot reach supplied noise radius {self.radius:g}")

    def affine(self,x,q):
        ns=x.shape[1]
        rhs=x+self.propagation_h@(q-self.incident)
        free=torch.cholesky_solve(rhs,self.factor)
        self.counts["DR_Cholesky_iteration_RHS"]+=ns
        self.counts["DR_affine_projections"]+=1
        parts=[]
        powers=[]
        for block in self.blocks:
            res=block.matrix@free.index_select(1,block.columns)-block.target
            rotated=block.spectral_vectors_h@res
            parts.append((block,rotated))
            powers.append(rotated.abs().square().sum(dim=1))
        energy=torch.cat(powers).detach().cpu().double().numpy()
        allowed=self.radius**2-self.floor
        if energy.sum()>allowed:
            eig=self.eigenvalues
            def quadratic(multiplier):
                self.counts["DR_multiplier_evaluations"]+=1
                return float(np.sum(energy/(1.+multiplier*eig)**2)-allowed)
            hi=1./max(eig)
            while quadratic(hi)>0.:
                hi*=4.
                if not np.isfinite(hi):
                    raise FloatingPointError("Unable to bracket data-ball multiplier")
            mu=brentq(quadratic,0.,hi,rtol=8*np.finfo(float).eps,xtol=1e-300)
            for block,z in parts:
                values=torch.as_tensor(block.eigenvalues[block.positive],dtype=z.real.dtype,device=z.device)
                correction=block.lifted_vectors@(z/(values[:,None]+1./mu))
                free.index_add_(1,block.columns,-correction)
        self.counts["DR_dense_G_RHS"]+=2*ns
        self.counts["DR_receiver_RHS"]+=ns
        return free,self.incident+self.propagation@free

    def material(self,x,q):
        self.counts["DR_material_projections"]+=1
        norm=torch.maximum(x.abs().amax(dim=1),q.abs().amax(dim=1))
        norm=torch.where(norm>0,norm,1.)
        xx,qq=x/norm[:,None],q/norm[:,None]
        a=xx.abs().square().sum(dim=1)
        c=qq.abs().square().sum(dim=1)
        b=(xx.conj()*qq).real.sum(dim=1)
        d=c-a
        root=-.5*(d+torch.copysign(torch.hypot(d,2*b),d))
        invalid=torch.full_like(root,torch.nan)
        root1=torch.where(b!=0,root/b,torch.where(d!=0,0.,invalid))
        root2=torch.where(root!=0,-b/root,invalid)
        lo,hi=self.lower/self.scale,self.upper/self.scale
        candidate=torch.stack((torch.full_like(root,lo),torch.full_like(root,hi),root1,root2),dim=1)
        valid=torch.isfinite(candidate)&(candidate>=lo)&(candidate<=hi)
        candidate=torch.where(valid,candidate,0.)
        radius=(1+candidate.square()).sqrt()
        difference=(xx[:,None,:]-candidate[:,:,None]*qq[:,None,:])/radius[:,:,None]
        distance=torch.where(valid,difference.abs().square().sum(dim=2),torch.inf)
        scalar=candidate.gather(1,distance.argmin(dim=1,keepdim=True))
        field=(q+scalar*x)/(1+scalar.square())
        return scalar*field,field,scalar[:,0]*self.scale


def run_dr(context,arm,iterations,stride,*,warm_steps=(50,50,50)):
    case=context.case
    warm=None
    if arm=="repair_dr_warm":
        warm=context.run("repair_beta_weak",steps=warm_steps)
        material=warm["material"].clone()
    else:
        material=torch.as_tensor(case.m_init.copy(),device=context.device,dtype=context.real_dtype)
    radius_details=None
    if arm=="repair_dr_control" and case.delta is not None:
        radius=case.delta
    else:
        radius,radius_details=noise_radius(case,context.counts)
    projection=FieldCurrentProjection(context,radius)
    audits=[] if warm is None else list(warm["audits"])
    best_phi=best_res=float("inf")
    best_material,best_step=None,0
    offset=0 if warm is None else warm["updates"]
    def audit(step,m):
        nonlocal best_phi,best_res,best_material,best_step
        try:
            result=context.lossless_audit(m)
        except PhysicalSolveError as error:
            audits.append(dict(step=step,qualified=False,reason=str(error),stage="DR"))
            return None
        phi=float(result["objective"])
        res=float(result["relative_data_residual"])
        qualifies=phi<best_phi
        if qualifies:
            best_phi,best_res,best_material,best_step=phi,res,m.clone(),step
        audits.append(dict(step=step,qualified=True,phi=phi,train_res=res,stage="DR",incumbent=qualifies,
                           audit_precision=result["audit_precision"],
                           max_state_relres=float(result["solve"].max_relative_residual)))
        return result["current"].to(context.dtype)
    initial=audit(offset,material)
    if initial is None:
        raise RuntimeError("The DR initial material has no qualified original state")
    x,q=initial/projection.scale,context.B+context.green0.apply(initial)
    for step in range(1,iterations+1):
        xc,qc,material=projection.material(x,q)
        xa,qa=projection.affine(2*xc-x,2*qc-q)
        x,q=x+xa-xc,q+qa-qc
        if step%stride==0 or step==iterations:
            audit(offset+step,material)
    return dict(material=best_material,material_final=material,best_step=best_step,phi=best_phi,train_res=best_res,
                audits=audits,dr_iterations=iterations,updates=iterations+offset,dr_data_radius=float(radius),
                dr_tail_noise=radius_details)


@torch.no_grad()
def run_dr_timed(case,arm,*,device="cuda",dtype=torch.complex64,iterations=300,stride=50,gamma=10.):
    device=torch.device(device)
    cuda=device.type=="cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        events[0].record()
    start,cpu=perf_counter(),process_time()
    counts=Counter()
    context=PhysicalContext(case,device=device,dtype=dtype,budget=Budget(gamma=gamma,use_graph=cuda),
                            counters=counts)
    result=run_dr(context,arm,iterations,stride)
    for key in ("material","material_final"):
        result[key]=result[key].detach().cpu().numpy()
    if cuda:
        events[1].record()
        torch.cuda.synchronize(device)
    result.update(wall_s=perf_counter()-start,CPU_s=process_time()-cpu,
                  device_interval_s=events[0].elapsed_time(events[1])/1000 if cuda else None,
                  gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                  FFT_2D=sum(v for k,v in counts.items() if k.endswith("_2D_transforms")),LU=counts["LU"],
                  dtype=str(dtype).removeprefix("torch."),device=str(device),counts=dict(counts))
    return result


UNIFIED_ARMS=("avl_repaired","avl_repaired_warm")


def open_unified_context(case,arm,*,device,dtype,budget,counts=None):
    """One public geometry/propagation rule dispatches the physical updates."""
    from scipy.fft import fft2
    from physics_avl_cie import schedule
    if arm not in UNIFIED_ARMS:
        raise ValueError(f"Unknown repaired physics arm {arm}")
    counts=Counter() if counts is None else counts
    upper=float(np.abs(fft2(case._kernel0)).max())
    counts["route_kernel_FFT_2D_transforms"]+=1
    beta=schedule(case)[1][0]
    branch="repair_unified_rebudget"
    if 0.<upper<beta and case.n<=2304:
        branch="repair_dr_warm" if arm=="avl_repaired_warm" else "repair_dr_tail"
        dtype=torch.complex128
    routing=dict(upper=upper,reference_beta=beta,branch=branch,fallback=None)
    return PhysicalContext(case,device=device,dtype=dtype,budget=budget,counters=counts),routing


def run_unified_context(context,routing,*,short_updates=None):
    budget=context.budget
    branch=routing["branch"]
    if branch.startswith("repair_dr_"):
        steps=budget.per_stage
        warm_steps=(50,50,50)
        if short_updates is not None:
            warm_steps=(10,5,5)
            steps=short_updates-(sum(warm_steps) if branch=="repair_dr_warm" else 0)
        try:
            result=run_dr(context,branch,steps,budget.audit_stride,warm_steps=warm_steps)
        except ValueError as error:
            numerical_fallback=str(error)
            if ("receiver tail" not in numerical_fallback and
                    "receiver map cannot reach" not in numerical_fallback):
                raise
            routing.update(branch="repair_unified_rebudget",fallback=numerical_fallback)
    if routing["branch"]=="repair_unified_rebudget":
        result=context.run(routing["branch"])
    result["optical_routing"]=routing
    return result


@torch.no_grad()
def run_unified_timed(case,arm,*,device="cuda",dtype=torch.complex64,budget=Budget()):
    """Include the route, its setup, every fallback, and original audits in the ledger."""
    device=torch.device(device)
    cuda=device.type=="cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        first,last=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        first.record()
    clock,cpu=perf_counter(),process_time()
    context,routing=open_unified_context(case,arm,device=device,dtype=dtype,budget=budget)
    result=run_unified_context(context,routing)
    for key in ("material","material_final","material_stage0"):
        if result.get(key) is not None:
            result[key]=result[key].detach().cpu().numpy()
    result.pop("current",None)
    if cuda:
        last.record()
        torch.cuda.synchronize(device)
    counts=context.counts
    result.update(wall_s=perf_counter()-clock,CPU_s=process_time()-cpu,
                  device_interval_s=first.elapsed_time(last)/1000 if cuda else None,
                  gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                  FFT_2D=sum(v for k,v in counts.items() if k.endswith("_2D_transforms")),
                  LU=counts["LU"],dtype=str(context.dtype).removeprefix("torch."),
                  device=str(device),counts=dict(counts))
    return result
