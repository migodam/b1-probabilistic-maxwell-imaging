"""Reciprocal positive-real RF regression and a held-frequency delay experiment."""
from argparse import ArgumentParser
import json
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ws1_common import (
    Budget, COARSE_SIDE, Deadline, History, P04_DIR, RawJointLikelihood, RawTerm, SOLVERS,
    TVPrior, WS1_DIR, atomic_npz, dbim_gn, dump_json, make_coarse, read_npz, score_arm, w2,
)
from graft_instrument import CompositeLink, ErrorBox

HERE = WS1_DIR
REPLAY = ("nl01_small_dots", "nl04_shell", "nl05_double_small")
MAX_LBFGS = 360
POSITIVE_R_FLOOR = 1e-4
INITIAL_TRANSMISSION = 0.75
FIT_HZ = 350e6
TEST_HZ = 425e6


def upper_sv(x):
    return float(np.linalg.svd(x,compute_uv=False)[0])


def physical_terminal_waves(s, gamma):
    """Redheffer connection at one or more physical terminators."""
    n=s.shape[0]//2
    s11,s12,s22=s[:n,:n],s[:n,n:],s[n:,n:]
    identity=np.eye(n)
    loop=identity-s22@gamma
    internal=gamma@np.linalg.solve(loop,np.broadcast_to(s12.T,gamma.shape))
    return s11+s12@internal,internal,loop


def gamma_from_y(y):
    eye=np.eye(y.shape[-1])
    return np.linalg.solve(eye+y,eye-y)


def admissibility(scattering, y):
    waves,_,loop=physical_terminal_waves(scattering,gamma_from_y(y))
    eigs=np.linalg.eigvalsh((y+y.conj().swapaxes(-1,-2))/2)
    return dict(min_re_terminal_y=float(np.min(eigs)),
                max_singular_upstream=upper_sv(scattering),
                max_singular_terminated=float(np.max(np.linalg.svd(waves,compute_uv=False)[... ,0])),
                min_singular_connection=float(np.min(np.linalg.svd(loop,compute_uv=False)[...,-1])),
                reciprocity_defect=float(np.linalg.norm(scattering-scattering.T)))


def realize_at_declared_background(link,ub):
    """Recover upstream RF S only after supplying an absolute background Y."""
    eye=np.eye(len(ub))
    q=link.D-ub
    s22=np.linalg.solve(eye+q,eye-q)
    s12=link.T@(eye+s22)/np.sqrt(2)
    s11=link.A+s12@np.linalg.solve(eye+s22,s12.T)
    return np.block([[s11,s12],[s12.T,s22]])


def regression(measured_bg, loads, ub, covariance, *, allow_reactance=False):
    """Fit a real positive definite normalized resistance with five fit-band waves."""
    start=perf_counter()
    n=ub.shape[0]
    eye=np.eye(2*n)
    indices=np.tril_indices(2*n)
    diagonal=indices[0]==indices[1]
    gamma=gamma_from_y(ub+loads)
    like=RawJointLikelihood(None,measured_bg,order="C",weight=2.,
                            separable_covariance=covariance[:])
    guess=np.block([[np.zeros((n,n)),INITIAL_TRANSMISSION*np.eye(n)],
                    [INITIAL_TRANSMISSION*np.eye(n),np.zeros((n,n))]])
    r0=np.linalg.solve(eye-guess,eye+guess)
    l0=np.linalg.cholesky(r0-POSITIVE_R_FLOOR*eye)
    x0=l0[indices].copy()
    x0[diagonal]=np.log(x0[diagonal])
    n_tri=len(x0)
    if allow_reactance:
        x0=np.r_[x0,np.zeros(n_tri)]

    def decode(x):
        lower=np.zeros((2*n,2*n))
        l_entries=x[:n_tri]
        lower[indices]=l_entries
        np.fill_diagonal(lower,np.exp(l_entries[diagonal]))
        resistance=lower@lower.T+POSITIVE_R_FLOOR*eye
        z=resistance
        if allow_reactance:
            h=np.zeros_like(resistance)
            h[indices]=x[n_tri:]
            h=h+np.tril(h,-1).T
            z=resistance+1j*h
        inv=np.linalg.solve(eye+z,eye)
        return lower,resistance,inv,eye-2*inv

    def objective(x):
        lower,_,inv,s=decode(x)
        means,internal,_=physical_terminal_waves(s,gamma)
        p=like.evaluate(None,means)
        connected=np.concatenate((np.broadcast_to(np.eye(n),internal.shape),internal),axis=-2)
        gradient_s=np.sum(connected.conj()@p.q_target@connected.conj().swapaxes(-1,-2),axis=0)
        gradient_z=2*inv.conj().T@gradient_s@inv.conj().T
        grd_r=gradient_z.real
        grd_l=(grd_r+grd_r.T)@lower
        packed=grd_l[indices]
        packed[diagonal]*=np.diag(lower)
        if allow_reactance:
            hgradient=gradient_z.imag
            packed_h=(hgradient+hgradient.T)[indices]
            packed_h[diagonal]*=.5
            packed=np.r_[packed,packed_h]
        return p.loss,packed

    initial, jac=objective(x0)
    vec=np.cos(np.arange(len(x0))*.73)
    vec/=np.linalg.norm(vec)
    step=2e-7
    finite=(objective(x0+step*vec)[0]-objective(x0-step*vec)[0])/(2*step)
    grad_difference=float(abs(finite-jac@vec)/max(abs(finite),1.))
    if grad_difference>2e-6:
        raise ArithmeticError(f"RF resistance differentiation differs by {grad_difference:.3g}.")
    bds=[(-3.,3.) if log_entry else (None,None) for log_entry in diagonal]
    if allow_reactance:
        bds += [(None,None)]*n_tri
    result=minimize(objective,x0,jac=True,method="L-BFGS-B",bounds=bds,
                    options=dict(maxiter=MAX_LBFGS,gtol=1e-8,ftol=1e-12,maxcor=20))
    _,r,_,s=decode(result.x)
    eig=np.linalg.eigvalsh(r)
    if eig[0]<=0 or upper_sv(s)>=1.0:
        raise ArithmeticError("Positive-resistance parameterization lost strict passivity.")
    diagnostics=dict(initial_background_nll=float(initial), selected_background_nll=float(result.fun),
                     min_resistance_eigenvalue=float(eig[0]),max_resistance_eigenvalue=float(eig[-1]),
                     iterations=int(result.nit),evaluations=int(result.nfev),stop=str(result.message),
                     norm_upstream=upper_sv(s),seconds=perf_counter()-start,
                     gradient_finite_difference_relative=grad_difference)
    return s,diagnostics


def to_composite(s,ub):
    n=len(ub)
    return ErrorBox(s[:n,:n],s[:n,n:],s[n:,n:]).composite(ub)


def delay_transfer(f,cycles,n):
    """Nonnegative, causal matched delays, exactly integer cycles at 350 MHz."""
    counts=cycles*(np.arange(n)%2)
    return np.diag(np.exp(2j*np.pi*f/FIT_HZ*counts))


def at_reference(s,d):
    n=d.shape[0]
    e=np.block([[d,np.zeros((n,n))],[np.zeros((n,n)),np.eye(n)]])
    return e@s@e.T


def rel(x,y):
    return float(np.linalg.norm(x-y)/np.linalg.norm(y))


def loss_background(pred,obs,fit):
    q=RawJointLikelihood(None,obs,order="C",weight=2.,
                         separable_covariance=w2.covariance_factors(fit,tuple(range(5))))
    return q.evaluate(None,pred).loss


def invert_material(fit,scenario,s):
    start=perf_counter()
    f=float(fit["frequency_hz"])
    model=make_coarse(f)
    ub=w2.inverse_matrix(model.Z_b)
    link=to_composite(s,ub)
    block=w2.make_block(model,f,model.Z_b)
    raw=fit["raw_obs"][scenario]
    term=RawTerm(raw[:5],raw[6],None,fit["loads"],link=link,
                 separable_covariance=w2.covariance_factors(fit))
    budget=Budget(90.,120)
    prior=TVPrior((COARSE_SIDE,COARSE_SIDE),w2.TV_WEIGHT,w2.TV_EPSILON)
    limits=(fit["material_box_real_upper"][scenario],fit["material_box_imag_upper"][scenario])
    history=History(block,term,budget,limits,prior)
    error=None
    try:
        stop=dbim_gn(history,np.zeros(COARSE_SIDE**2,dtype=complex),link,update_nuisance_every=0)
    except Deadline:
        stop="wall_limit"
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
        stop,error="numerical_failure",str(exc)
    best=history.best
    if best is None:
        raise RuntimeError(f"No physically replayed material from this fit ({stop}).")
    row=dict(scenario_index=scenario,scenario_id=str(fit["scenario_ids"][scenario]),
             observation_id=str(fit["observation_ids"][scenario]),front_end=w2.FRONTS[2],
             method="F2_positive_resistance",solver=SOLVERS[0],stop_reason=stop,error=error,
             wall_seconds=perf_counter()-start,outer_iterations=int(history.count["outer_iterations"]),
             iteration_limit=120,selected_iteration=best.iteration,
             selected_exact_state_relative=best.state.relative_residual,operator_counts=dict(block.counts),
             training_trace=history.points)
    arrays=dict(chi=best.chi.reshape(COARSE_SIDE,COARSE_SIDE),fit_Z_b=model.Z_b,fit_nominal_Z_b=model.Z_b,
                fit_link_a=link.A,fit_link_t=link.T,fit_link_d=link.D,fit_current=best.state.J,
                fit_total_field=best.state.E,fit_predicted_latent_delta=best.point.delta)
    return row,arrays


def prepare():
    fit=read_npz(P04_DIR/"data/fit_observations.npz")
    freq=float(fit["frequency_hz"])
    ub=w2.inverse_matrix(make_coarse(freq).Z_b)
    output=HERE/"physical_rf_online"
    output.mkdir(exist_ok=True)
    for i,name in enumerate(fit["scenario_ids"]):
        name=str(name)
        path=output/f"{name}.npz"
        if path.exists() and path.with_suffix(".json").exists():
            continue
        s,calibration=regression(fit["raw_obs"][i,:5],fit["loads"],ub,
                                 w2.covariance_factors(fit,tuple(range(5))))
        row=dict(scenario_index=i,scenario_id=name, physical_rf_fit=calibration,
                 calibration_information="350 MHz ordered five background waves and nominal terminal admittance")
        data={"S_upstream": s}
        if name in REPLAY:
            row["material_inversion"], endpoint=invert_material(fit,i,s)
            data.update(endpoint)
        atomic_npz(path,data)
        dump_json(path.with_suffix(".json"),row)
        print(f"{name}: fit NLL {calibration['selected_background_nll']:.1f}, "
              f"DUT replay {'yes' if name in REPLAY else 'no'}, {calibration['seconds']:.1f}s RF",flush=True)


def evaluate():
    fit=read_npz(P04_DIR/"data/fit_observations.npz")
    output=HERE/"physical_rf_online"
    for name in fit["scenario_ids"]:
        if not (output/f"{name}.npz").is_file():
            raise RuntimeError("All background and material fits must be sealed before loading the held band.")
    held=read_npz(P04_DIR/"data/frequency_holdout.npz")
    offline=read_npz(P04_DIR/"data/offline_truth_and_circuit.npz")
    cases=json.loads((HERE/"ws1_passivity_audit.json").read_text())["per_case_table_viii_audit"]
    exact_data=json.loads((HERE/"ws1_table_viii_results.json").read_text())["rows_120"]
    model=make_coarse(float(held["frequency_hz"]))
    ub_350=w2.inverse_matrix(make_coarse(FIT_HZ).Z_b)
    ub_425=w2.inverse_matrix(model.Z_b)
    block=w2.make_block(model,TEST_HZ,model.Z_b)
    rows = []
    output_hold=HERE/"physical_rf_scored"
    output_hold.mkdir(exist_ok=True)
    for i,name in enumerate(fit["scenario_ids"]):
        path=output/f"{name}.npz"
        fit_meta=json.loads(path.with_suffix(".json").read_text())
        data=read_npz(path)
        s=data["S_upstream"]
        rec_trial=fit_meta.get("material_inversion")
        if rec_trial is not None:
            score_arm(rec_trial,data,fit,held,offline,{False:model})
            atomic_npz(output_hold/f"{name}.npz",data)
        fits={}
        for method in ("F2_immediate_joint","F2_fixed_gls","F2_gls_fisher"):
            source=next(r for r in exact_data if r["scenario_id"]==name and r["solver"]==SOLVERS[0] and r["method"]==method)
            source_dir=P04_DIR if source["source"]=="sealed_p04_table_viii" else HERE
            endpoint=read_npz(source_dir/source["arrays"])
            combo=CompositeLink(endpoint["fit_link_a"],endpoint["fit_link_t"],endpoint["fit_link_d"])
            assumed=realize_at_declared_background(combo,ub_350)
            d_hat=block.forward(endpoint["chi"].ravel())
            p425=physical_terminal_waves(s,gamma_from_y(ub_425+np.array([0*d_hat,d_hat])))[0]
            pfit=physical_terminal_waves(s,gamma_from_y(ub_350+np.array([0*d_hat,endpoint["fit_predicted_latent_delta"]])))[0]
            real425=offline["raw_clean"][i,1]
            delta_ref=real425[6]-real425[0]
            fits[method]=dict(upstream_norm_at_nominal_background=upper_sv(assumed),
                              nominal_upstream_reciprocity_defect=float(np.linalg.norm(assumed-assumed.T)),
                              prior_material_l2=source["material_l2_relative"],
                              prior_holdout_err=source["holdout_raw_increment_relative_clean"],
                              known_instrument_same_material_holdout_err=
                                  source["holdout_common_physics_raw_increment_relative_clean"],
                              positive_resistance_same_material_holdout_err=rel(p425[1]-p425[0],delta_ref),
                              positive_resistance_same_material_raw_target_fit=float(
                                  np.linalg.norm(pfit[1]-fit["raw_obs"][i,6]) / np.linalg.norm(fit["raw_obs"][i,6])),
                              positive_resistance_425_states=admissibility(s,ub_425+np.concatenate((
                                  held["loads"],d_hat[None]))),
                              prior_passivity_425=cases[str(name)][method]["passivity_425"])
            if method=="F2_fixed_gls":
                terminal_forecast=ub_425+np.concatenate((held["loads"],d_hat[None]))
        alias_s1=at_reference(s,delay_transfer(FIT_HZ,1,len(ub_350)))
        alias_350_error=rel(alias_s1,s)
        predicted = {}
        for cycles in (0,1,2):
            candidate=at_reference(s,delay_transfer(TEST_HZ,cycles,len(ub_425)))
            predicted[cycles]=physical_terminal_waves(candidate,gamma_from_y(terminal_forecast))[0]
        # Two cases share identically measured 350 MHz waves. Only the optional five
        # 425 MHz background waves select one of the nominal delay hypotheses.
        original_clean=offline["raw_clean"][i,1]
        original_noisy=held["raw_obs"][i]
        noise=original_noisy-original_clean
        tracked=[]
        for true_cycles in (0,1):
            e=delay_transfer(TEST_HZ,true_cycles,len(ub_425))
            clean=e@original_clean@e.T
            measured_425_background=clean[:5]+noise[:5]
            scores={key:loss_background(pm[:5],measured_425_background,held) for key,pm in predicted.items()}
            selected=min(scores,key=scores.get)
            selected_ref=clean[6]-clean[0]
            tracked.append(dict(true_cycles=true_cycles, chosen_using_five_extra_bg_waves=selected,
                                background_only_cost=scores,
                                no_425_refresh_increment_rel=rel(predicted[0][5]-predicted[0][0],selected_ref),
                                five_bg_refresh_increment_rel=rel(predicted[selected][5]-predicted[selected][0],selected_ref),
                                altered_input_gamma=upper_sv(at_reference(s,e))))
        rows.append(dict(**fit_meta, previous_endpoints=fits, exact_350_alias_error=alias_350_error,
                         true_425_alias_relative_difference=rel(predicted[1]-predicted[0],predicted[0]),
                         legal_425_background_refresh=tracked))
    dump_json(HERE/"physical_rf_model_results.json",dict(
        description="Strictly positive-real resistance model; matched nonnegative delays form two causal realizations.",
        phase_sign="s=-i omega; exp(-s tau)",calibration_inputs="five 350 MHz backgrounds",
        delayed_refresh_inputs="five extra 425 MHz backgrounds, no target",rows=rows))
    print(f"Physical RF forecasts scored for {len(rows)} conditions and {len(REPLAY)} reruns.",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","score"))
    args=parser.parse_args()
    with threadpool_limits(1):
        {"fit":prepare,"score":evaluate}[args.phase]()
