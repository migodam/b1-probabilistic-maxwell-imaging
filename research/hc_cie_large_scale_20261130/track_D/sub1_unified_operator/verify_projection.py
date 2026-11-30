"""Check the normal equations and the exact zero-loss limit on public cases."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json

from run_d1 import ROOT, STAGE, load_case
import numpy as np
import torch

from physics_avl_cie import PhysicalContext
from repair_physics import attenuate_lags
from unified import ARMS, SCALE, SoftProjection, dose, solve
from repair_dr import source_groups


def ratio(x,y):
    return float(torch.linalg.norm(x)/torch.linalg.norm(y))


def check(key):
    case=load_case(key,bundle=STAGE/"supplement_online")
    ctx=PhysicalContext(case,device="cpu",dtype=torch.complex128)
    depth,details=dose(case,ctx.counts)
    reference=attenuate_lags(case,0.)
    assert np.array_equal(reference,case._kernel0)
    p=SoftProjection(ctx,attenuate_lags(case,depth/case.roi_L),details["sigma_work"])
    rng=np.random.default_rng(30311120)
    random_complex=lambda: torch.as_tensor(rng.normal(size=case.B.shape)+1j*rng.normal(size=case.B.shape))
    x,q=random_complex(),random_complex()
    j,f=p.affine(x,q)
    normal=x+p.propagation_h@(q-p.incident)
    h=torch.eye(case.n,dtype=torch.complex128)+p.propagation_h@p.propagation
    deltas=[]
    weight = np.sqrt(2*np.linalg.norm(case.B)**2/int(case.mask.sum())) / details["sigma_work"]
    for rows,cols in source_groups(case):
        cols=torch.as_tensor(cols)
        s=torch.as_tensor(case.S[rows]*(weight*SCALE))
        y=torch.as_tensor(case.Y[np.ix_(rows,cols)]*weight)
        target=normal.index_select(1,cols)+s.mH@y
        dense=torch.linalg.solve(h+s.mH@s,target)
        given=j.index_select(1,cols)
        val=ratio(given-dense,dense)
        deltas.append(val)
    ctx32=PhysicalContext(case,device="cpu",dtype=torch.complex64)
    p32=SoftProjection(ctx32,attenuate_lags(case,depth/case.roi_L),details["sigma_work"])
    j32,_=p32.affine(x.to(torch.complex64),q.to(torch.complex64))
    fp32=ratio(j32.to(torch.complex128)-j,j)
    atten=[]
    for scale in (1., .3, .1, .03, .01, 0.):
        test=replace(case,S=scale*case.S)
        candidate,_=dose(test,ctx.counts)
        atten.append([scale,candidate])
    # Rescaling the coordinate units of both the receiver and the data leaves
    # the white coordinates and the dose invariant when the noise scale follows.
    test=replace(case,S=.3*case.S,Y=.3*case.Y,delta=None if case.delta is None else .3*case.delta)
    unit_change=abs(dose(test,ctx.counts)[0]-depth)
    state=ratio(f-p.incident-p.propagation@j,f)
    if max(deltas)>2e-8 or state>1e-12 or atten[-1][1]!=0:
        raise RuntimeError(f"projection qualification failed {key} {deltas} {state}")
    return dict(observation=key, groups=len(p.blocks), maximum_woodbury_direct_error=max(deltas),
                fp32_vs_fp64_relative_error=fp32, calibrated_unit_change_dose_absolute_error=unit_change,
                affine_state_relative_error=state, zero_kernel_identical=True,
                fixed_data_receiver_gain_perturbation=atten, depth_features=details)


def label_invariance():
    case=load_case("r13_fresh_0000",bundle=STAGE/"supplement_online")
    renamed=replace(case,id="label_probe",case_id="austria_eps7_400MHz",
                    suite="fresnel_2005",cohort="label_probe",measured=True)
    result={}
    for arm in ARMS:
        a,first=solve(case,arm,"cpu",steps=3,stride=3)
        b,second=solve(renamed,arm,"cpu",steps=3,stride=3)
        result[arm]=dict(predicts_same_arrays=all(np.array_equal(a[k],b[k]) for k in a),
                         predicts_same_dose=first["applied_optical_depth"]==second["applied_optical_depth"],
                         same_score=first["phi"]==second["phi"])
        if not all(result[arm].values()):
            raise RuntimeError("renaming public metadata affected unified updates")
    masked=np.zeros_like(case.mask)
    selected=np.flatnonzero(case.mask)[:8]
    masked.flat[selected]=True
    under=replace(case,mask=masked,Y=np.where(masked,case.Y,0))
    value,features=dose(under,Counter())
    if value!=0 or features["visibility"]!=0:
        raise RuntimeError("determinant visibility disagrees with tangential data dimensions")
    return dict(algorithm_label_invariance=result,underdetermined_dose=value,
                retained_complex_channels=int(masked.sum()),probed_modes=features["born_direction_count"])


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows=[check(k) for k in ("r13_fresh_0000",
                            "fresnel_2001_dielTM_dec8f_2GHz__continuous")]
    print(json.dumps(rows,indent=2))
    path=ROOT/"qualification/PROJECTION_CHECK.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows,indent=2)+"\n")
    (path.parent/"LABEL_INVARIANCE.json").write_text(json.dumps(label_invariance(),indent=2)+"\n")
