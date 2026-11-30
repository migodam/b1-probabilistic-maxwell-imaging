"""An asymptotic propagation control and a physical-cross-source material safeguard."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg
import torch


@dataclass(frozen=True)
class Intervention:
    path_attenuation: bool = False
    anchor: str | None = None
    limit_phase_error: bool = False
    amplitude_limit: str | None = None
    coherent_readout: str | None = None
    guard: bool = False
    masked_visibility: bool = False
    native_small_domain: bool = False
    native_beta: bool = False
    scaled_beta: bool = False
    weak_depth_if_scaled: bool = False
    zero_depth_if_scaled: bool = False
    original_current_beta: bool = False
    physical_feedback: str | None = None
    response_damping: bool = False
    reallocate_locked_steps: bool = False

    def depth(self, kL, gamma):
        cap = .05*kL if self.limit_phase_error else 1.
        return min(1., cap, (17./kL)**gamma)


INTERVENTIONS = {
    "repair_distance": Intervention(path_attenuation=True),
    "repair_visible": Intervention(anchor="visible"),
    "repair_distance_visible": Intervention(path_attenuation=True,anchor="visible"),
    "repair_refresh": Intervention(path_attenuation=True,anchor="refresh"),
    "repair_phase_cap": Intervention(limit_phase_error=True),
    "repair_coherence_early": Intervention(amplitude_limit="early"),
    "repair_coherence_all": Intervention(amplitude_limit="all"),
    "repair_distance_coherence": Intervention(path_attenuation=True,amplitude_limit="early"),
    "repair_phase_coherence": Intervention(limit_phase_error=True,amplitude_limit="early"),
    "repair_coherent": Intervention(coherent_readout="early"),
    "repair_coherent_all": Intervention(coherent_readout="all"),
    "repair_distance_coherent": Intervention(path_attenuation=True,coherent_readout="early"),
    "repair_phase_coherent": Intervention(limit_phase_error=True,coherent_readout="early"),
    "repair_masked_visibility": Intervention(masked_visibility=True),
    "repair_native_beta": Intervention(native_beta=True,limit_phase_error=True),
    "repair_small_native": Intervention(native_small_domain=True),
    "repair_small_native_loss": Intervention(native_small_domain=True,limit_phase_error=True),
    "repair_small_native_coherent": Intervention(native_small_domain=True,limit_phase_error=True,
                                                 coherent_readout="early"),
    "repair_native_masked": Intervention(native_small_domain=True,limit_phase_error=True,
                                         masked_visibility=True),
    "repair_beta": Intervention(scaled_beta=True),
    "repair_beta_weak": Intervention(scaled_beta=True,weak_depth_if_scaled=True),
    "repair_beta_material_only": Intervention(scaled_beta=True,weak_depth_if_scaled=True,
                                               original_current_beta=True),
    "repair_beta_routed": Intervention(scaled_beta=True,weak_depth_if_scaled=True,masked_visibility=True),
    "repair_beta_lossless": Intervention(scaled_beta=True,zero_depth_if_scaled=True),
    "repair_feedback": Intervention(physical_feedback="data"),
    "repair_feedback_reset": Intervention(physical_feedback="reset"),
    "repair_beta_feedback": Intervention(scaled_beta=True,weak_depth_if_scaled=True,
                                         physical_feedback="data"),
    "repair_response": Intervention(response_damping=True),
    "repair_response_feedback": Intervention(response_damping=True,physical_feedback="data"),
    "repair_spectral_unified": Intervention(scaled_beta=True,weak_depth_if_scaled=True,
        masked_visibility=True,response_damping=True),
    "repair_gentle_coherence": Intervention(coherent_readout="gentle"),
    "repair_masked_rebudget": Intervention(masked_visibility=True,reallocate_locked_steps=True),
    "repair_unified_rebudget": Intervention(scaled_beta=True,weak_depth_if_scaled=True,masked_visibility=True,
                                           response_damping=True,reallocate_locked_steps=True),
}


def attenuate_lags(case,alpha):
    """Keep each real-frequency disk factor, phase and self term exactly."""
    grid=case.centers.reshape(case.shape+(2,))
    h,w=case.shape
    u,v=grid[1,0]-grid[0,0],grid[0,1]-grid[0,0]
    iy,ix=np.arange(1-h,h),np.arange(1-w,w)
    displacement=iy[:,None,None]*u+ix[None,:,None]*v
    distance=np.linalg.norm(displacement,axis=-1)
    kernel=case._kernel0.copy()
    rows,cols=np.ix_(iy%kernel.shape[0],ix%kernel.shape[1])
    kernel[rows,cols]*=np.exp(-alpha*distance)
    return kernel


def limit_material(J,E,proposal,weights,lower,upper):
    """Bound artificial Möbius increase by the real-current LS estimate."""
    field_power=((E.real.square()+E.imag.square())*weights).sum(dim=1)
    cross=((E.real*J.real+E.imag*J.imag)*weights).sum(dim=1)
    readout=cross/field_power.clamp_min(torch.finfo(field_power.dtype).tiny)
    readout=readout.clamp(lower,upper)
    ceiling=(readout+(readout-lower)).clamp(lower,upper)
    return torch.minimum(proposal,ceiling)


def coherent_current(J,E,weights,lower,beta=None):
    """Shrink the orthogonal current component only in the material subproblem."""
    field=((E.real.square()+E.imag.square())*weights).sum(dim=1)
    cross=((E.real*J.real+E.imag*J.imag)*weights).sum(dim=1)
    tiny=torch.finfo(field.dtype).tiny
    x=torch.where(field>tiny,cross/field.clamp_min(tiny),lower)
    orthogonal=J-x[:,None]*E
    off=((orthogonal.real.square()+orthogonal.imag.square())*weights).sum(dim=1)
    u=x-lower
    pos=u.clamp_min(0.)
    if beta is None:
        numerator=pos
        reference=u
    else:
        reference=lower+pos+1./beta
        numerator=reference
    rho=numerator*field.sqrt()/(reference.square()*field+off).clamp_min(tiny).sqrt()
    return (lower+pos)[:,None]*E+rho[:,None]*orthogonal


def reciprocity_coverage(case,counts):
    """Fraction of virtual receiver-illumination energy represented by observed sources."""
    patterns={}
    for receiver,source_mask in enumerate(case.mask):
        if np.any(source_mask):
            patterns.setdefault(source_mask.tobytes(),[]).append(receiver)
    represented=total=0.
    for rows in patterns.values():
        indices=np.flatnonzero(case.mask[rows[0]])
        inc=case.B[:,indices]
        u,s,_=linalg.svd(inc,full_matrices=False,check_finite=False)
        supported=s>np.finfo(float).eps*max(inc.shape)*s[0]
        virtual=case.S[rows].T
        coeff=u[:,supported].conj().T@virtual
        represented+=float(np.vdot(coeff,coeff).real)
        total+=float(np.vdot(virtual,virtual).real)
        counts["reciprocity_illumination_SVD"]+=1
    return min(1.,represented/total) if total>0 else 1.
