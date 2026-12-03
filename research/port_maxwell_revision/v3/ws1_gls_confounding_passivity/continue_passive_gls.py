"""A causal RLC realization of admissible 350 MHz fixed-GLS networks."""
from argparse import ArgumentParser
import json

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from fit_physical_rf import (FIT_HZ, TEST_HZ, admissibility, gamma_from_y, physical_terminal_waves,
                             realize_at_declared_background, regression, rel, upper_sv)
from ws1_common import Budget, P04_DIR, SOLVERS, WS1_DIR, atomic_npz, build_front_end, dump_json, make_coarse, read_npz, w2

ONLINE=WS1_DIR/"passive_gls_continuation_at_350.npz"
ONLINE_DETAILS=WS1_DIR/"passive_gls_continuation_at_350.json"


def split_positive_real(s):
    identity=np.eye(len(s))
    z=np.linalg.solve(identity-s,identity+s)
    r=(z.real+z.real.T)/2
    x=(z.imag+z.imag.T)/2
    e,v=eigh(x,check_finite=False)
    p=(v*np.maximum(e,0))@v.T
    m=(v*np.maximum(-e,0))@v.T
    if eigh(r,eigvals_only=True,check_finite=False)[0]<=0:
        raise ValueError("The declared-background impedance is not strictly positive real at the fitting point.")
    return r,m,p


def scattering(real_r,inductive,capacitive,frequency_hz):
    scale=frequency_hz/FIT_HZ
    z=real_r+1j*(capacitive/scale-scale*inductive)
    identity=np.eye(len(z))
    return identity-2*np.linalg.solve(identity+z,identity)


def prepare():
    fit=read_npz(P04_DIR/"data/fit_observations.npz")
    real_m,inductive,capacitive,admissible,closes=[],[],[],[],[]
    diagnostics=[]
    for case,name in enumerate(fit["scenario_ids"]):
        adapter,_=build_front_end(fit,case,"F2_fixed_gls",Budget(90.,120))
        ub=np.linalg.solve(adapter.anchor_z,np.eye(len(adapter.anchor_z)))
        original=realize_at_declared_background(adapter.term.link,ub)
        original_norm=upper_sv(original)
        valid=original_norm<1
        if valid:
            fitted=original
            measurement_regression=None
        else:
            fitted,measurement_regression=regression(fit["raw_obs"][case,:5],fit["loads"],ub,
                    w2.covariance_factors(fit,tuple(range(5))),allow_reactance=True)
        r,l,c=split_positive_real(fitted)
        match=rel(scattering(r,l,c,FIT_HZ),fitted)
        if match>1e-10:
            raise ArithmeticError("The RLC model must exactly reproduce its physical fitting-point chart.")
        diagnostics.append(dict(scenario=str(name),original_fixed_gls_upstream_norm=original_norm,
                                realized_original_directly=valid,background_gls_refit=measurement_regression,
                                fit_point_model_difference=rel(fitted,original)))
        real_m.append(r)
        inductive.append(l)
        capacitive.append(c)
        admissible.append(valid)
        closes.append(match)
    atomic_npz(ONLINE,dict(R=np.array(real_m),L=np.array(inductive),C_inverse=np.array(capacitive),
                           admissible=np.array(admissible),fit_point_relative_closure=np.array(closes),
                           observation_ids=fit["observation_ids"]))
    dump_json(ONLINE_DETAILS,diagnostics)


def score():
    forecast=read_npz(ONLINE)
    diagnostics=json.loads(ONLINE_DETAILS.read_text())
    fit=read_npz(P04_DIR/"data/fit_observations.npz")
    offline=read_npz(P04_DIR/"data/offline_truth_and_circuit.npz")
    table=json.loads((WS1_DIR/"ws1_table_viii_results.json").read_text())["rows_120"]
    model=make_coarse(TEST_HZ)
    ub=w2.inverse_matrix(model.Z_b)
    block=w2.make_block(model,TEST_HZ,model.Z_b)
    rows=[]
    for i,name in enumerate(fit["scenario_ids"]):
        assert name in str(forecast["observation_ids"][i])
        results=next(r for r in table if r["method"]=="F2_fixed_gls" and r["solver"]==SOLVERS[0] and r["scenario_id"]==name)
        endpoint=read_npz(WS1_DIR/results["arrays"])
        d=block.forward(endpoint["chi"].ravel())
        selected_y=ub+np.concatenate((fit["loads"],d[None]))
        y_ref=offline["raw_clean"][i,1,6]-offline["raw_clean"][i,1,0]
        parameters=[forecast[k][i] for k in ("R","L","C_inverse")]
        s425=scattering(*parameters,TEST_HZ)
        # One shared nonnegative reactance matrix can be added to both energy
        # storage terms without changing the 350 MHz impedance.
        order=len(s425)
        q=(np.eye(order)+np.roll(np.eye(order),1,axis=1))
        q=0.25*q@q.T
        r,l,c=parameters
        stress_same_point_fit=rel(scattering(r,l+q,c+q,FIT_HZ),scattering(r,l,c,FIT_HZ))
        stress_425=scattering(r,l+q,c+q,TEST_HZ)
        wave=physical_terminal_waves(s425,gamma_from_y(selected_y))[0]
        extra=physical_terminal_waves(stress_425,gamma_from_y(selected_y))[0]
        rows.append(dict(**diagnostics[i],status="ok", native_fixed_gls_holdout=results["holdout_raw_increment_relative_clean"],
                         ordinary_rlc_holdout=rel(wave[5]-wave[0],y_ref),
                         extra_storage_rlc_holdout=rel(extra[5]-extra[0],y_ref),
                         extra_storage_fit_point_closure=stress_same_point_fit,
                         extra_storage_425_response_difference=rel(extra,wave),
                         realization_350_relative_error=float(forecast["fit_point_relative_closure"][i]),
                         ordinary_rlc_admissibility=admissibility(s425,selected_y),
                         extra_storage_rlc_admissibility=admissibility(stress_425,selected_y)))
    dump_json(WS1_DIR/"passive_gls_continuation_results.json",dict(
        method="passive 350 MHz physical fit or exact realization when admissible, then RLC continuation; no 425 MHz observations fitted",
        storage="R+(s/omega0)L+(omega0/s)C_inverse, s=-i omega",rows=rows))
    print(f"Evaluated {len(rows)} physically extensible networks.",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","score"))
    args=parser.parse_args()
    with threadpool_limits(1):
        {"prepare":prepare,"score":score}[args.phase]()
