"""Independently replay the historical wave ratios and local sensitivity metrics."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

for variable in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
from compact_models import ART
from active_state import active_state
from background_models import full_port, nominal, inverse, point_model
from graft_data import COARSE_SIDE, FREQUENCIES_HZ, LIGHT_M_S
from graft_instrument import CompositeLink, physical_error_box
from graft_refinement import TVPrior
from port_maxwell_block import MaxwellFactory, RawJointLikelihood
from run_classical_graft import TV_EPSILON, TV_WEIGHT, covariance_factors, dump_json, load, material_metrics, relative

BG = ART / 'report_revision' / 'background'
W2 = ART / 'w2_classical_graft'
WIDTH = 1.5


def wire_rc(field, chi, green, receive):
    """Direct open-port solve on the nonzero support, in the original coordinates."""
    idx=np.flatnonzero(chi)
    current= np.linalg.solve(np.eye(len(idx))-chi[idx,None]*green[np.ix_(idx,idx)],
                             chi[idx,None]*field[idx])
    return receive[:,idx]@current


def full_wave(link,d):
    return link.predict(d)-link.predict(np.zeros_like(d))


def replay_noise_ratios(fit, hold, data):
    previous=json.loads((W2/'audit_v2_rf_isolation.json').read_text())['rows']
    new=[]
    for band,obs in enumerate((fit,hold)):
        f=float(obs['frequency_hz'])
        n=len(data['Z_b'][band])
        u=inverse(data['Z_b'][band])
        link=physical_error_box(n).composite(u)
        _,bg,_=nominal(f)
        p=obs['covariance']
        s=n**2
        dc=p[-s:,-s:]+p[:s,:s]-p[-s:,:s]-p[:s,-s:]
        std=np.sqrt(dc.trace().real)
        l=cholesky(dc,lower=True)
        for i,x in enumerate(data['chi_coarse'][:4]):
            dz=wire_rc(bg.B,x,bg.G,bg.C)
            truth_u=inverse(data['Z_b'][band]+dz)-u
            model_u=-u@dz@u
            e=full_wave(link,model_u)-full_wave(link,truth_u)
            val=np.linalg.norm(e)/std
            row=previous[band*4+i]['change_only_Gv_to_G_open']
            w=np.linalg.norm(solve_triangular(l,e.ravel(),lower=True))/n
            np.testing.assert_allclose([val,w],[row['in_differenced_noise_RMS'],row['in_whitened_noise_RMS']],
                                       rtol=2e-10,atol=2e-11)
            new.append(dict(frequency_hz=f,material=i,sigma_norm=std,
                            fixed_material_difference_relative=relative(e,full_wave(link,truth_u)),
                            ratio_difference_noise=val,whitened_ratio=w))
    return new


def point_and_voltage_equivalence(physical):
    out=[]
    for f in FREQUENCIES_HZ:
        _,bg,_=nominal(float(f))
        model=point_model(float(f),False)
        b=model.block.B
        c=model.block.S_rx
        g=model.block.dense_G()
        y=bg.U
        for case,x in enumerate(physical['chi_coarse'][:4]):
            direct=wire_rc(b@ y,x,g-b@y@c,-y@c)
            v=model.forward(x)
            d=relative(v-direct,direct)
            assert d < 2e-12
            out.append(dict(frequency_hz=float(f),material=case,relative_difference=d))
    return out


def exact_hessian(prior,chi,channels):
    n=chi.size
    mat=np.zeros((prior.edge_count,n),dtype=np.float64)
    idx=np.arange(prior.edge_count)
    mat[idx,prior._high]=1
    mat[idx,prior._low]=-1
    d=mat@chi
    d0=np.hypot(abs(d),prior.epsilon)
    if channels==1:
        w=prior._scale*prior.epsilon**2/d0**3
        return mat.T@(w[:,None]*mat)
    a,b=d.real,d.imag
    hh=mat.T@((prior._scale*(1/d0-a*a/d0**3))[:,None]*mat)
    kk=mat.T@((prior._scale*(1/d0-b*b/d0**3))[:,None]*mat)
    hk=mat.T@((-prior._scale*a*b/d0**3)[:,None]*mat)
    return np.block([[hh,hk],[hk,kk]])


def local_data(fit,hold,truth,archive):
    f=float(fit['frequency_hz'])
    _,bg,_=nominal(f)
    exact=active_state(full_port(f,bg))
    point=point_model(f,False)
    normalized=point_model(f,True)
    exact_link=physical_error_box(len(bg.U)).composite(bg.U)
    prior=TVPrior((COARSE_SIDE,)*2,TV_WEIGHT,TV_EPSILON)
    results=[]
    for case,cid in enumerate(fit['scenario_ids'][:4]):
        filename=BG/'results'/'factorial'/(str(cid)+'__fresh_full__p0.000__estimate.npz')
        with np.load(filename,allow_pickle=False) as pred:
            x_full=pred['chi'].ravel()
            gls_link=CompositeLink(*(pred['fit_link_'+k] for k in ('A','T','D')))
        hi_imag = fit['material_box_imag_upper'][case]
        for position,x in (('truth',truth['chi_coarse'][case]),('hat_x',x_full)):
            link = exact_link if position=='truth' else gls_link
            engine=exact.state(x)
            q=exact.forward(x,engine)
            J_analytic=link.jvp(q,exact.diagonal_jacobian(x,engine))
            like=RawJointLikelihood(None,np.zeros_like(q),order='C',weight=2.,
                                    separable_covariance=covariance_factors(fit,(6,)))
            cw=like.whiten_jacobian(None,J_analytic)
            n=x.size
            pack=lambda dx: np.r_[dx.real,dx.imag]
            if hi_imag:
                J=np.block([[cw.real,-cw.imag],[cw.imag,cw.real]])
                x_param=pack(x)
                hi=np.r_[np.repeat(fit['material_box_real_upper'][case],n),np.repeat(hi_imag,n)]
            else:
                J=np.vstack([cw.real,cw.imag])
                x_param=x.real
                hi=np.repeat(fit['material_box_real_upper'][case],n)
            test_direction=np.cos(.87*np.arange(J.shape[1]))
            trial=test_direction[:n]+1j*test_direction[n:] if hi_imag else test_direction
            eps=1e-6
            fd=(link.predict(exact.forward(x+eps*trial))-link.predict(exact.forward(x-eps*trial)))/(2*eps)
            whitened_fd=pack(like.whiten_jacobian(None,fd[...,None])[:,0])
            error=relative(J@test_direction-whitened_fd,whitened_fd)
            U,s,_=np.linalg.svd(J,full_matrices=False)
            rank=np.sum(s>1e-10*s[0])
            zero=rank!=272
            if zero:
                print('observed numerical rank differs:',cid,position,rank)
            active=(x_param>1e-3)&(x_param<hi-1e-3)
            h=exact_hessian(prior,x,2 if hi_imag else 1)
            j0=J[:,active]
            hv=(j0.T@j0+h[np.ix_(active,active)])+1e-10*np.eye(active.sum())
            for label,block in (('Fig16_Point',point),('Fig16_PointRef',normalized)):
                diff=link.predict(block.forward(x))-link.predict(q)
                e=pack(like.whiten_jacobian(None,diff[...,None])[:,0])
                norm=np.dot(e,e)
                c=U.T@e
                frac_orth=np.dot(c[rank:],c[rank:])/norm
                frac_weak=np.dot(c[(s<.01*s[0])&(s>=1e-10*s[0])],c[(s<.01*s[0])&(s>=1e-10*s[0])])/norm
                dx=np.linalg.solve(hv,-j0.T@e)
                miss=e+j0@dx
                frac_left=np.dot(miss,miss)/norm
                rel_dx=np.linalg.norm(dx)/np.linalg.norm(truth['chi_coarse'][case])
                prior_metrics=archive['svd_and_bias_at_'+position][str(cid)]['models'][label]
                np.testing.assert_allclose(
                    [frac_orth,frac_weak,frac_left,rel_dx],
                    [prior_metrics['svd_energy_fractions']['exact_ker_JT'],
                     prior_metrics['svd_energy_fractions']['weak_lt_0p01_s1'],
                     prior_metrics['tv_data_filter']['exact_tv_box_rejected_residual_frac'],
                     prior_metrics['linearized_bias_rel_truth']['exact_tv_box']],
                    atol=2e-9,rtol=3e-6)
                results.append(dict(case=str(cid),point=position,model=label,
                    numerical_real_rank=int(rank),normal_fraction=float(frac_orth),
                    energy_in_small_singular_values=float(frac_weak),reg_residual_energy_fraction=float(frac_left),
                    material_shift_relative_truth=float(rel_dx),raw_whitened_directional_derivative_error=error))
    return results


def verify_archived_material_scores(truth):
    result=[]
    for path in sorted((HERE/'task_a_runs').glob('*.json')):
        row=json.loads(path.read_text())
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as saved:
            g=truth['chi_coarse'][row['case_index']].reshape((COARSE_SIDE,)*2)
            np.testing.assert_array_equal(g,saved['truth'])
            metrics=material_metrics(saved['chi'],g)
        keys=('material_l2_relative','support_iou','target_interior_l2_relative','background_ghost_l2_over_total_truth')
        np.testing.assert_allclose([metrics[k] for k in keys],[row[k] for k in keys],atol=2e-14,rtol=1e-13)
        result.append(dict(file=path.name,**{k:metrics[k] for k in keys}))
    return result


def original_geometry_receipt(fit,truth):
    xy=truth['fine_xy']
    antennas=fit['aperture_points']
    k=LIGHT_M_S/float(fit['frequency_hz'])
    return [
        dict(closest_aperture_m=float(np.min(cdist(antennas,xy[np.abs(chi)>=.35]))),
             closest_aperture_in_wavelengths=float(np.min(cdist(antennas,xy[np.abs(chi)>=.35]))/k))
        for chi in truth['chi_fine'][:4]]


def main():
    with threadpool_limits(limits=1):
        fit,hold,truth=(load(p) for p in ('fit_observations.npz','frequency_holdout.npz',
                                         'offline_truth_and_circuit.npz'))
        archive=json.loads((HERE/'ws2_projection_audit.json').read_text())
        audited=replay_noise_ratios(fit,hold,truth)
        point_conversion=point_and_voltage_equivalence(truth)
        metrics=verify_archived_material_scores(truth)
        sensitivity=local_data(fit,hold,truth,archive)
        geometry=original_geometry_receipt(fit,truth)
    dump_json(HERE/'nominal_independent_audit.json',dict(
        feedback_omission_wave_differences=audited,point_feedback_identity=point_conversion,
        recalculated_task_a_material_metrics=metrics,local_sensitivity=sensitivity,
        old_target_to_aperture_distances=geometry))
    print('replayed',len(audited),'historical wave ratios,',len(metrics),'saved material scores,',
          len(sensitivity),'local err projections')
    print('directional derivative max',max(x['raw_whitened_directional_derivative_error'] for x in sensitivity))
    print('Point forward identity max',max(x['relative_difference'] for x in point_conversion))
    print('old min distance wavelengths',geometry)


if __name__=='__main__':
    main()
