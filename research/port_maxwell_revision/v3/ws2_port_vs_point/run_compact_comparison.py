"""Fit all compact data with fixed instrument parameters, then score separately."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits

from compact_models import (HERE, GEOMETRIES, LIMITS, MODELS, SHAPE, compact_background,
                            from_background, recovered_physics)
from graft_data import atomic_npz
from graft_instrument import CompositeLink, fit_initial, physical_error_box
from graft_refinement import TVPrior, dbim_gn
from graft_solvers import Budget, Deadline, History, RawTerm
from port_maxwell_block import ContractError, RawJointLikelihood
from run_classical_graft import TV_EPSILON, TV_WEIGHT, covariance_factors, dump_json, material_metrics, relative
from run_dbim_fixture_ablation import refit_five_backgrounds

DATA = HERE / 'compact_data'
RESULT = HERE / 'compact_results'
SEALED = RESULT / 'predictions'
EXPECTED_ERROR = (ContractError, ValueError, np.linalg.LinAlgError, FloatingPointError)


@lru_cache(maxsize=1)
def acquisition():
    return load_file(DATA / 'fit_observations.npz')


def load_file(path):
    with np.load(path, allow_pickle=False) as a:
        return dict(a)


def link_at(frequency, boundary):
    u = compact_background(frequency, boundary).U
    return physical_error_box(len(u)).composite(u)


def fit_one(task):
    case_index, model = task
    data = acquisition()
    cid = str(data['scenario_ids'][case_index])
    name = cid+'__'+model
    output = SEALED / (name+'.npz')
    manifest = SEALED / (name+'.json')
    if output.is_file() and manifest.is_file():
        return json.loads(manifest.read_text())
    f = float(data['frequency_hz'])
    boundary = cid.split('__')[-1]
    assert boundary in GEOMETRIES
    budget = Budget(90.,120)
    calibration_elapsed = 0.
    if model == 'full_fixed_gls':
        cal_time = perf_counter()
        initial, _ = fit_initial(data['loads'], data['raw_obs'][case_index,:5])
        fit_link, _ = refit_five_backgrounds(data,case_index,initial,budget)
        calibration_elapsed = perf_counter()-cal_time
    else:
        fit_link = link_at(f,boundary)
    block = from_background(f,boundary,model)
    wave = data['raw_obs'][case_index]
    cov = covariance_factors(data, (5,))
    term = RawTerm(wave[:0],wave[5],None,data['loads'][:0], link=fit_link,separable_covariance=cov)
    prior = TVPrior(SHAPE,TV_WEIGHT,TV_EPSILON)
    history = History(block,term,budget,LIMITS,prior)
    err = None
    try:
        stop = dbim_gn(history,np.zeros(np.prod(SHAPE)),fit_link)
    except Deadline:
        stop = 'wall_limit'
    except EXPECTED_ERROR as exc:
        stop,err = 'numerical_failure',f'{type(exc).__name__}: {exc}'
    row = dict(case_index=case_index, observation_id=str(data['observation_ids'][case_index]),
               case=cid, boundary=boundary, model=model, stop_reason=stop, error=err,
               online_elapsed_s=budget.elapsed(), calibration_seconds=calibration_elapsed,
               raw_measurement_states=['target'] if model!='full_fixed_gls' else
               ['shunt_off','shunt_g','shunt_2g','shunt_diagonal','shunt_ring','target'],
               state_factorizations=int(block.counts['state_factorizations']),
               selected_iteration=int(history.best.iteration) if history.best else None,
               material_array=output.name if history.best else None)
    if history.best is not None:
        best = history.best
        atomic_npz(output,dict(
            material=best.chi.reshape(SHAPE), raw_target_fit=fit_link.predict(best.point.delta), raw_delta_u_fit=best.point.delta,
            fit_link_A=fit_link.A,fit_link_T=fit_link.T,fit_link_D=fit_link.D,
            fit_target_observation=wave[5], observed_fit_id=data['observation_ids'][case_index],
            denormalized_objective_trace=np.array([r['objective'] for r in history.points]),
            data_objective_trace=np.array([r['data_objective'] for r in history.points])))
    dump_json(manifest,row)
    return row


def increment(link,dut_difference):
    return link.predict(dut_difference)-link.predict(np.zeros_like(dut_difference))


def score_one(row,fit,hold,truth):
    name = row['material_array']
    if name is None:
        return row | {'status':'no_candidate'}
    saved = load_file(SEALED / name)
    chi = saved['material'].ravel()
    m = row['model']
    ix = row['case_index']
    env = row['boundary']
    fc,fh = float(fit['frequency_hz']),float(hold['frequency_hz'])
    truth_field = truth['coarse'][ix].reshape(SHAPE)
    cold_a = truth['raw_clean'][0,ix]
    cold_b = truth['raw_clean'][1,ix]
    true_hold = cold_b[-1] - cold_b[0]
    obs_hold = hold['raw_obs'][ix,-1]-hold['raw_obs'][ix,0]
    reference_link = link_at(fh,env)
    if m=='full_fixed_gls':
        fit_link = CompositeLink(*(saved[f'fit_link_{k}'] for k in ('A','T','D')))
        predicted_link = fit_link.transport(compact_background(fh,env).U-compact_background(fc,env).U)
    else:
        predicted_link = reference_link
    held = increment(predicted_link,from_background(fh,env,m).forward(chi))
    equal_physics = increment(reference_link,from_background(fh,env,'full_port').forward(chi))
    like = RawJointLikelihood(None,fit['raw_obs'][ix,-1],order='C',weight=2.,
                              separable_covariance=covariance_factors(fit,(5,)))
    residual = like.evaluate(None,saved['raw_target_fit']).whitened_residual
    metrics = material_metrics(saved['material'],truth_field)
    row = row | metrics | dict(
        marginal_fit_complex_noise_rms=float(np.linalg.norm(residual)/np.sqrt(2*saved['raw_target_fit'].size)),
        hold_id=str(hold['observation_ids'][ix]),
        fitted_truth_error=relative(saved['raw_target_fit']-cold_a[-1],cold_a[-1]-cold_a[0]),
        held_wave_relative_clean=relative(held-true_hold,true_hold),
        held_wave_relative_noisy=relative(held-obs_hold,obs_hold),
        held_common_physics_relative=relative(equal_physics-true_hold,true_hold),
        status='finite_prediction')
    atomic_npz(RESULT/name, saved|dict(
        held_wave_prediction=held,held_common_physics_prediction=equal_physics,
        held_clean_difference=true_hold, held_observed_difference=obs_hold))
    return row


def model_discrepancies(fit,hold,truth):
    rows = []
    diagnostics = []
    for band,data in enumerate((fit,hold)):
        f = float(data['frequency_hz'])
        covs = covariance_factors(data,tuple(range(6)))
        state,rx,tx = covs
        variance_diff = float((state[-1,-1]+state[0,0]-state[-1,0]-state[0,-1]).real)
        delta_cov = variance_diff*np.kron(rx,tx)
        sigma_diff = np.sqrt(delta_cov.trace().real)
        chol = cholesky(delta_cov,lower=True)
        for ix,cid in enumerate(data['scenario_ids']):
            env = str(cid).split('__')[-1]
            chi = truth['coarse'][ix]
            exact_link = link_at(f,env)
            full_diff = from_background(f,env,'full_port').forward(chi)
            full_w = increment(exact_link,full_diff)
            fine_w = truth['raw_clean'][band,ix,-1]-truth['raw_clean'][band,ix,0]
            background = compact_background(f,env)
            diag = recovered_physics(f,env,chi)
            if env == 'pec':
                diag['induced_propagation_pec_correction_ratio'] = relative(background.G-background.G_open,background.G_open)
            diagnostics.append(diag | dict(case=str(cid), frequency_hz=f))
            for m in (*MODELS, 'diagonal_point','diagonal_reference_point','fine_reference',
                      *(['without_pec_propagation'] if env=='pec' else [])):
                if m=='full_fixed_gls':
                    b = Budget(90,8)
                    init,_ = fit_initial(fit['loads'],fit['raw_obs'][ix,:5])
                    estimated,_ = refit_five_backgrounds(fit,ix,init,b)
                    if band:
                        u_recent = background.U
                        u_old = compact_background(float(fit['frequency_hz']),env).U
                        estimated = estimated.transport(u_recent-u_old)
                    observed_delta = increment(estimated,full_diff)
                elif m=='fine_reference':
                    observed_delta = fine_w
                else:
                    observed_delta = increment(exact_link,from_background(f,env,m).forward(chi))
                delta = observed_delta-full_w
                rows.append(dict(case=str(cid),model=m,frequency_hz=f,boundary=env,
                    relative_to_full_model_increment=relative(delta,full_w),
                    difference_over_noise_rms=float(np.linalg.norm(delta)/sigma_diff),
                    whitened_complex_rms=float(
                        np.linalg.norm(solve_triangular(chol,delta.ravel(),lower=True))/np.sqrt(delta.size))))
    return rows,diagnostics


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=2)
    args=cli.parse_args()
    SEALED.mkdir(parents=True,exist_ok=True)
    fit=acquisition()
    tasks=[(i,m) for i,cid in enumerate(fit['scenario_ids'])
           for m in (*MODELS,*(['without_pec_propagation'] if cid.endswith('__pec') else []))]
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=args.workers) as pool:
        estimated=[]
        for row in pool.map(fit_one,tasks):
            estimated.append(row)
            print(f"done {row['case']} {row['model']}: {row['stop_reason']}, {row['online_elapsed_s']:.1f} sec",flush=True)
    # Material and held raw waves are opened only after every prediction has been written.
    hold=load_file(DATA/'frequency_holdout.npz')
    truth=load_file(DATA/'truth_scoring.npz')
    with threadpool_limits(limits=1):
        rows=[score_one(row,fit,hold,truth) for row in estimated]
        fixed_differences,diagnostics=model_discrepancies(fit,hold,truth)
    dump_json(RESULT/'comparison.json',dict(rows=rows,fixed_material_model_differences=fixed_differences,
              physical_diagnostics=diagnostics,stop_reasons=dict(Counter(r['stop_reason'] for r in rows))))
    for r in rows:
        print(r['case'],r['model'],round(r.get('material_l2_relative',np.nan),4),
              round(100*r.get('held_wave_relative_clean',np.nan),2),flush=True)


if __name__=='__main__':
    main()
