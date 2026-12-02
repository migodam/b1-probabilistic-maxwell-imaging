"""Replay the restricted-metric perturbation certificate on audited material snapshots."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import splu
from scipy.special import jv

from pcie_single import HERE, load_original
from pcie_spectrum import currents
from large_helmholtz import _components
from part1_io import write_json


def bound(reference, newer, old_beta, beta, synthesis, delta_wave, detector, state_weight):
    p0, p1 = 1./(reference+1/old_beta), 1./(newer+1/beta)
    terms = cell_rows(synthesis, delta_wave, reference, p0, state_weight)
    updated = cell_rows(synthesis, delta_wave, newer, p1, state_weight)
    total = np.vstack((terms, detector))
    m0 = total.conj().T @ total
    root = linalg.cholesky(m0, check_finite=False)
    difference = updated-terms
    scaled = linalg.solve_triangular(root.conj().T,difference.conj().T,lower=True,
                                     check_finite=False).conj().T
    theta = float(linalg.svdvals(scaled, check_finite=False)[0])
    if old_beta==beta:
        w = synthesis-delta_wave/old_beta
        cache = linalg.solve_triangular(root.conj().T,w.conj().T,lower=True,
                                         check_finite=False).conj().T
        theta_upper = float(state_weight*np.linalg.norm((p1-p0)[:,None]*cache))
    else:
        theta_upper = float(np.linalg.norm(scaled))
    next_total = np.vstack((updated, detector))
    eig = linalg.eigvalsh(next_total.conj().T @ next_total, m0, check_finite=False)
    lower, upper = max(0.,1.-theta)**2, (1.+theta)**2
    if eig[0]+1e-10 < lower or eig[-1] > upper+1e-10 or theta > theta_upper+1e-10:
        raise AssertionError((theta,theta_upper,eig[[0,-1]],lower,upper))
    return dict(beta=[old_beta,beta], exact_theta=theta, certified_upper=theta_upper,
                observed_lambda_interval=eig[[0,-1]].tolist(), exact_theta_enclosure=[lower,upper],
                sufficient_bound_nonvacuous=theta_upper<1,
                certified_condition_upper=None if theta_upper>=1 else ((1+theta_upper)/(1-theta_upper))**2,
                empirical_inf_relative_change=float(np.max(abs(newer-reference)/(.5*(newer+reference)+1/beta))))


def cell_rows(synthesis, delta_wave, material, weight, state_weight):
    return state_weight*weight[:,None]*(synthesis+material[:,None]*delta_wave)


def run(case_id):
    start=perf_counter()
    case=load_original(case_id)
    target=HERE/"production/fixed"/case_id/"p_hard.npz"
    with np.load(target,allow_pickle=False) as f:
        snapshots=f["candidate_chi"][f["candidate_qualified"] & f["candidate_within_wall_budget"]]
    synthesis=currents(case,5)["hard"]
    l0,_=_components(case.shape,np.zeros(case.n),case.k0,case.roi_L,case.radius,4)
    kr=case.k0*case.radius
    q=np.pi*case.radius**2/case.dx**2*(2*jv(1,kr)/kr)*case.k0**2
    wave=q*splu(l0).solve(synthesis)
    s=case.S[case.mask[:,0]]@synthesis/np.linalg.norm(case.Y[case.mask[:,0],0])
    w=1./np.linalg.norm(case.B[:,0])
    checks=[]
    for n,(a,b) in enumerate(zip(snapshots[:-1],snapshots[1:])):
        checks.append(dict(index=n,kind="consecutive_paid_material",**bound(a,b,6.,6.,synthesis,wave,s,w)))
    a,b=snapshots[len(snapshots)//2:len(snapshots)//2+2]
    for alpha in (0.01,.03,.1):
        checks.append(dict(kind="interpolated_material_probe",fraction=alpha,
                           **bound(a,(1-alpha)*a+alpha*b,6.,6.,synthesis,wave,s,w)))
    checks.append(dict(kind="cross_beta_probe",**bound(a,b,6.,2.,synthesis,wave,s,w)))
    return dict(case=case_id, wall_s=perf_counter()-start, source=0,
                source_trajectory=str(target.relative_to(HERE)), native_mf=5, checks=checks)


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    report=[run(x) for x in ("austria_eps4_400MHz","austria_eps7_400MHz")]
    write_json(HERE/"verification/refresh_bounds.json", dict(probes=report))
    print(sum(len(p["checks"]) for p in report),
          sum(v["sufficient_bound_nonvacuous"] for p in report for v in p["checks"]))
