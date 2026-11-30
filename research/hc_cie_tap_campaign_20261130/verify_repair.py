"""Authoritative zero-label checks for the new propagation and readout formulas."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy import linalg
import torch

from campaign_inputs import load_case
from gpu_solver import TorchGreen,material_seed
from physics_avl_cie import receiver_modes,schedule
from repair_physics import attenuate_lags,coherent_current,reciprocity_coverage

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def rel(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def verify():
    rng=np.random.default_rng(2026113002)
    counts=Counter()
    case=load_case("r13_fresh_0044",bundle=HERE/"stage1_online")
    flat=TorchGreen(case._kernel0,case.shape,counts)
    alpha=.7/case.roi_L
    damped=TorchGreen(attenuate_lags(case,alpha),case.shape,counts)
    gd=flat.dense().numpy()
    distance=linalg.norm(case.centers[:,None,:]-case.centers[None,:,:],axis=-1)
    target=gd*np.exp(-alpha*distance)
    actions=rng.normal(size=(case.n,3))+1j*rng.normal(size=(case.n,3))
    transform_error=rel(damped.apply(torch.as_tensor(actions)).numpy(),target@actions)
    diagonal_error=float(np.max(np.abs(np.diag(target)-np.diag(gd))))
    adjoint_error=rel(damped.adjoint(torch.as_tensor(actions)).numpy(),target.conj().T@actions)
    phase_psd=float(np.linalg.eigvalsh(np.exp(-alpha*distance))[0])
    field=torch.as_tensor(rng.normal(size=(80,9))+1j*rng.normal(size=(80,9)))
    mixture=torch.as_tensor(rng.uniform(.02,6.,80))
    w=torch.as_tensor(rng.uniform(.5,2.,9))
    fixed=mixture[:,None]*field
    fixed_error=rel(coherent_current(fixed,field,w,.02),fixed)
    j=fixed+torch.as_tensor(rng.normal(size=(80,9))+1j*rng.normal(size=(80,9)))
    beta=1.1
    a=(field.abs().square()*w).sum(dim=1)
    x=((field.conj()*j).real*w).sum(dim=1)/a
    v=((j-x[:,None]*field).abs().square()*w).sum(dim=1)/a
    u=x-.02
    t=.02+u.clamp_min(0.)
    rho=u.clamp_min(0.)/(u.square()+v).sqrt()
    analytic=(t+beta*rho.square()*v/(1+beta*t)).clamp(.02,20.)
    actual=material_seed(coherent_current(j,field,w,.02),field,mixture,beta,w,.02,20.)
    formula_error=rel(actual,analytic)
    confidence={}
    cases=("austria_eps3p5_400MHz_limited180","austria_eps3p5_600MHz",
           "austria_eps7_400MHz","FoamTwinDielTM_8GHz_6tx","FoamDielExtTM_6GHz_6tx")
    for key in cases:
        c=load_case(key,bundle=HERE/"stage1_online")
        ratios=[]
        receiver_modes(c,schedule(c)[2],counts,stability_ratios=ratios,common_stability=True)
        cov=reciprocity_coverage(c,counts)
        confidence[key]=dict(C=cov,stability=min(ratios),Q=(1-cov)*min(ratios)**2)
    jd,groups=receiver_modes(case,schedule(case)[2],counts)
    currents=rng.normal(size=jd.shape)+1j*rng.normal(size=jd.shape)
    corrected=currents.copy()
    err=[]
    for columns,v in groups:
        corrected[:,columns]+=jd[:,columns]-v@(v.conj().T@currents[:,columns])
        err.append(rel(v.conj().T@corrected[:,columns],v.conj().T@jd[:,columns]))
    errors=dict(path_forward=transform_error,path_adjoint=adjoint_error,self_interaction=diagonal_error,
                physical_fixed_state=fixed_error,coherent_closed_formula=formula_error,
                feedback_visible_projection=max(err))
    assert max(errors.values())<1e-9
    assert phase_psd>=-1e-12
    assert all((v["Q"]>=.5)==name.startswith("Foam") for name,v in confidence.items())
    return dict(status="PASS",did_read_truth=False,errors=errors,minimum_attenuation_kernel_eigenvalue=phase_psd,
                visibility=confidence,counts=dict(counts))


if __name__=="__main__":
    result=verify()
    target=HERE/"verification"/"REPAIR_PHYSICS_CHECK_CPU.json"
    target.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
