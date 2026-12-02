"""Offline DEV only: whitened weak-core sensitivity and wave-grid checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, lstsq
from scipy.optimize import lsq_linear, minimize

from contract import (ALL, BATH, C0, F_HZ, N_IMAGE, N_SOURCE, N_RECEIVER, PML,
                      RECEIVER_XY, SIDE, SOURCE_XY, VIEW_NAMES, basis_matrix, columns, mean_downsample, pole, view)
from fine_forward import green
from nine_point import NinePointTM
from generate import maps, spectrum, specimen


def svd_basis(A):
    u, s, v = np.linalg.svd(A, full_matrices=False)
    active = s > max(s[0]*1e-8, 1e-30)
    return u[:, active], s


def fit_blocks(jax, basis, spatial, bands):
    template = np.stack([jax[f] @ spatial[f].ravel() for f in bands])
    return [template * basis[np.array(bands), p, None]
            for p in range(basis.shape[1])]


def as_mat(templates, whitening):
    matrix = np.column_stack([(z*whitening[:, None]).ravel() for z in templates])
    return np.vstack([matrix.real, matrix.imag])


def audited_case(tag, twin, public, private, specimen_info, wide=False, bounded=False, sphere=False):
    with np.load(private/f'{tag}_material.npz', allow_pickle=False) as p:
        material = dict(p)
    with np.load(private/f'{twin}_material.npz', allow_pickle=False) as p:
        pure = dict(p)
    truth = material['contrast']
    host = pure['contrast']
    weak_mask = material['core_template']
    wall_mask = material['shell']
    real_bc = material['bath']
    bath_delta = real_bc-BATH
    baseline = host-bath_delta[:, None, None]
    name = 'full05'
    source, receiver, dose, _ = view(name)
    xsrc, xrec = SOURCE_XY[source], RECEIVER_XY[receiver]
    wave = NinePointTM(N_IMAGE, SIDE, F_HZ, xsrc, xrec, BATH, **PML)
    step_mm = .001
    centers = np.eye(2)*step_mm
    perturbations = [
        ('x_center', {'shift':specimen_info['shift']+centers[0]}, {'shift':specimen_info['shift']-centers[0]}),
        ('y_center', {'shift':specimen_info['shift']+centers[1]}, {'shift':specimen_info['shift']-centers[1]}),
        ('wall_thickness', {'hole':specimen_info['hole']-step_mm/specimen_info['a']},
         {'hole':specimen_info['hole']+step_mm/specimen_info['a']})]
    geometry = []
    host_true = spectrum(specimen_info['host'])
    for label, up, down in perturbations:
        plus_wall, plus_shell, _, _ = maps({**specimen_info,**up}, 96)
        minus_wall, minus_shell, _, _ = maps({**specimen_info,**down}, 96)
        wall_diff = mean_downsample((plus_wall-minus_wall)/2, 3)
        shell_diff = mean_downsample((plus_shell-minus_shell)/2, 3)
        geometry.append((host_true-real_bc)[:,None,None]*shell_diff
                        + (host_true-specimen_info['bath_einf'])[:,None,None]*(wall_diff-shell_diff))
    wall_fine, _, _, _ = maps(specimen_info, 96)
    wall_amplitude = mean_downsample(wall_fine, 3)
    J, baths = [], [[],[]]
    bath_scale = (0.01, 0.01)
    for f in ALL:
        data, _, jac = wave.solve(f, BATH+baseline[f], derivative=True)
        J.append(jac.reshape(-1, N_IMAGE**2))
        k0 = 2*np.pi*F_HZ[f]/C0
        directions = ((bath_scale[0], 1-wall_amplitude),
                      (bath_scale[1]*pole(46.)[f], 1-wall_mask))
        for j,(epsilon_step,shape) in enumerate(directions):
            change = []
            for sign in (-1, 1):
                epsilon = BATH + sign * epsilon_step
                # Keep perturbed baths passive while centering this discrete derivative around a tiny positive loss.
                shift_loss = 1j*max(0., abs(epsilon_step.imag)+1e-6)
                epsilon += shift_loss
                perturbed = NinePointTM(N_IMAGE, SIDE, [F_HZ[f]], xsrc, xrec, epsilon, **PML)
                d = perturbed.forward_one(0, BATH+baseline[f]+(shift_loss+sign*epsilon_step)*shape)
                direct = green(k0*np.sqrt(epsilon), xrec[:, None]-xsrc)
                change.append(d+direct)
            baths[j].append(np.diff(np.array(change), axis=0)[0].ravel()/2)
    J, baths = np.array(J), np.array(baths)
    wall_template = np.broadcast_to(wall_mask, (len(ALL), N_IMAGE, N_IMAGE))
    weak_template = np.broadcast_to(weak_mask, wall_template.shape)
    signed_q = truth-host
    signed = np.stack([J[f] @ signed_q[f].ravel() for f in ALL])
    l0 = np.zeros((len(ALL), len(ALL)*2), dtype=complex)
    for f in ALL:
        l0[f, 2*f:2*f+2] = [1, 1j]
    geometry_columns = [np.stack([J[f] @ g[f].ravel() for f in ALL]) for g in geometry]
    physical_cols = {name: columns(name) for name in ('flat', 'single', 'dual')}
    physical_cols['frequency_free'] = l0
    weak_cols = physical_cols['dual']
    # Orthonormal spectral-RMS metric, fixing the same weak space for every nuisance law.
    spectrum_metric = np.vstack((weak_cols.real, weak_cols.imag))/np.sqrt(len(ALL))
    _, spec_s, spec_vh = np.linalg.svd(spectrum_metric, full_matrices=False)
    weak_orthonormal = weak_cols @ (spec_vh.T/spec_s)
    full_weak = fit_blocks(J, weak_orthonormal, weak_template, ALL)
    if wide:
        return wide_shell_space(J, geometry_columns, baths, full_weak, signed,
                                wall_mask, tag, twin, private, physical_cols, bounded=bounded, sphere=sphere)
    spectra_grid = {}
    for n in (32, 64):
        if n == 32:
            q0 = host
            q1 = truth
        else:
            full_truth = material['full_eps']
            full_host = pure['full_eps']
            x = (np.arange(n)+.5)*full_truth.shape[-1]/n-.5
            y, x = np.meshgrid(x, x, indexing='ij')
            from scipy.ndimage import map_coordinates
            q0 = np.array([map_coordinates(a, [y, x], order=1) for a in full_host])-BATH
            q1 = np.array([map_coordinates(a, [y, x], order=1) for a in full_truth])-BATH
        op = NinePointTM(n, SIDE, F_HZ, xsrc, xrec, BATH, **PML)
        spectra_grid[n] = {'shape': op.computational_n, 'negative': op.forward(q0+BATH),
                           'positive': op.forward(q1+BATH)}
    results = {}
    for name in VIEW_NAMES:
        ns, nr, scale, _ = view(name)
        with np.load(private/f'{tag}_{name}.npz', allow_pickle=False) as p:
            measurement = dict(p)
        with np.load(private/f'{twin}_{name}.npz', allow_pickle=False) as p:
            actual_weak = measurement['clean_train']-p['clean_train']
        local_drift = measurement['empty_drift']
        sigma = measurement['true_noise_rms']
        selection = (nr[:, None]*N_SOURCE+ns).ravel()
        whitening = np.sqrt(2)*scale/sigma
        G = [a[:, selection] for a in geometry_columns]+[v[:,selection] for v in baths]
        W = as_mat([w[:, selection] for w in full_weak], whitening)
        uw, raw_w = svd_basis(W)
        r = as_mat([signed[:, selection]], whitening)[:, 0]
        actual_cal = (np.sqrt(2)*actual_weak/sigma[:, None, None]).ravel()
        actual_r = np.r_[actual_cal.real, actual_cal.imag]
        methods = {}
        for law in physical_cols:
            nuisance = fit_blocks(J, physical_cols[law], wall_template, ALL)
            n = as_mat(G+[base[:, selection] for base in nuisance], whitening)
            un, nsing = svd_basis(n)
            project = lambda a: a-un@(un.T@a)
            angular_sv = np.linalg.svd(project(uw), compute_uv=False)
            weak_singular = np.linalg.svd(project(W), compute_uv=False)
            widths = []
            for f in ALL:
                wvec = W.reshape(2, len(ALL), -1, W.shape[-1])[:, f].reshape(-1, W.shape[-1])
                nvec = n.reshape(2, len(ALL), -1, n.shape[-1])[:, f].reshape(-1, n.shape[-1])
                un_band, _ = svd_basis(nvec)
                uw_band, _ = svd_basis(wvec)
                smin_b = np.linalg.svd(uw_band-un_band@(un_band.T@uw_band), compute_uv=False)[-1]
                widths.append(float(np.rad2deg(np.arcsin(np.clip(smin_b,0,1)))))
            actual_project = project(actual_r)
            matching_n = np.linalg.lstsq(n, actual_r, rcond=1e-8)[0]
            normal_cos = (n.T @ actual_r)/np.maximum(np.linalg.norm(n,axis=0)*np.linalg.norm(actual_r),1e-30)
            methods[law] = {
                'rows': n.shape[0], 'nuisance_columns': n.shape[1],
                'nuisance_rank': int(un.shape[1]), 'weak_rank': int(uw.shape[1]),
                'nuisance_sigma_max': float(nsing[0]), 'weak_raw_singular': raw_w.tolist(),
                'weak_projected_singular': weak_singular.tolist(),
                'min_angle_deg': float(np.rad2deg(np.arcsin(np.clip(angular_sv[-1], 0, 1)))),
                'min_angle_by_band_deg': widths,
                'signed_projected_d': float(np.linalg.norm(project(r))),
                'known_core_normal_cosine': normal_cos.tolist(),
                'nuisance_fit_center_mm_thickness_mm_bath_001': matching_n[:5].tolist(),
                'fine_exact_core_projected_d': float(np.linalg.norm(actual_project)),
                'fine_exact_core_projected_abs_frobenius': float(np.linalg.norm(
                    (actual_project[:len(actual_project)//2].reshape(len(ALL),-1)
                     +1j*actual_project[len(actual_project)//2:].reshape(len(ALL),-1))
                    * (sigma[:,None]/np.sqrt(2))))}
        grids = {}
        for n, record in spectra_grid.items():
            sel = np.ix_(ALL, nr, ns)
            yp = scale*record['positive'][sel]
            yn = scale*record['negative'][sel]
            y = measurement['clean_train']
            realized = np.linalg.norm(measurement['train_noise'])
            grids[n] = {
                'padded_n': record['shape'], 'port_relative': float(np.linalg.norm(yp-y)/np.linalg.norm(y)),
                'coarse_fraction_noise': float(np.linalg.norm(yp-y)/realized),
                'coarse_minus_fine_core_delta_over_noise': float(np.linalg.norm(yp-yn-actual_weak)/realized),
                'fine_core_delta_over_noise': float(np.linalg.norm(actual_weak)/realized),
            }
        results[name] = {'known_core_jacobian_d': float(np.linalg.norm(r)),
                         'known_core_fine_d': float(np.linalg.norm(actual_r)),
                         'noise_abs_by_band': sigma.tolist(),
                         'drift_port_over_noise': float(np.linalg.norm(local_drift)/np.linalg.norm(measurement['train_noise'])),
                         'grid': grids, 'whole_band_and_individual': methods}
    return {'dev_id': tag, 'dev_twin': twin, 'view': results}


def physical_sphere_distances(matrix, exact, geometry_bounds, spectral_modes):
    n = matrix.shape[1]
    scale = np.r_[geometry_bounds, np.full(n-5,.25)]
    lhs = matrix*scale
    gram = lhs.T@lhs
    linear = lhs.T@exact
    lip = eigh(gram,subset_by_index=[n-1,n-1],eigvals_only=True)[0]*1.0000001
    previous = np.zeros(n)
    accelerated = previous.copy()
    tau = 1.
    for iteration in range(1600):
        candidate = accelerated-(gram@accelerated-linear)/lip
        candidate[:5] = np.clip(candidate[:5],-1,1)
        coeffs = candidate[5:].reshape(spectral_modes,-1)
        coeffs /= np.maximum(1,np.linalg.norm(coeffs,axis=0))
        next_tau = (1+np.sqrt(1+4*tau*tau))/2
        accelerated = candidate+(tau-1)/next_tau*(candidate-previous)
        previous, tau = candidate, next_tau
    r = exact-lhs@previous
    upper = np.linalg.norm(r)
    unit = r/max(upper,1e-30)
    dual_gradient=lhs.T@unit
    cap = np.sum(np.abs(dual_gradient[:5]))+np.sum(
        np.linalg.norm(dual_gradient[5:].reshape(spectral_modes,-1),axis=0))
    lower = max(0,unit@exact-cap)
    return {'feasible_residual_upper_d':float(upper),'dual_residual_lower_d':float(lower),
            'iterations':iteration+1,'common_spectral_rms_ball_radius':.25,
            'geometric_limits_mm_and_bath_001':geometry_bounds.tolist()}


def wide_shell_space(J, geometric, baths, full_weak, signed, wall_mask, tag, twin, private, laws, bounded=False, sphere=False):
    basis = basis_matrix()
    inside = np.asarray(basis.T @ wall_mask.ravel()).ravel()
    total = np.asarray(basis.sum(axis=0)).ravel()
    active = (total>1e-8) & (inside>0.25*total)
    projected_bases = np.stack([(basis[:,active].T @ j.T).T for j in J])
    output = {}
    for name in ('full05','half10'):
        ns,nr,scale,_ = view(name)
        select = (nr[:,None]*N_SOURCE+ns).ravel()
        with np.load(private/f'{tag}_{name}.npz',allow_pickle=False) as po:
            noise = po['true_noise_rms']
            yp = po['clean_train']
        with np.load(private/f'{twin}_{name}.npz',allow_pickle=False) as po:
            y = yp-po['clean_train']
        white = np.sqrt(2)*scale/noise
        direction = (np.sqrt(2)*y/noise[:,None,None]).ravel()
        exact = np.r_[direction.real,direction.imag]
        W = as_mat([z[:,select] for z in full_weak],white)
        U, s = svd_basis(W)
        geometry = as_mat([z[:,select] for z in [*geometric,*baths]],white)
        blocks = projected_bases[:,select]
        whitened = blocks*white[:,None,None]
        shape = whitened.shape[:2]
        results={}
        for key,spec in laws.items():
            if key == 'frequency_free':
                band_bases = [svd_basis(np.block([[z.real,-z.imag],[z.imag,z.real]]))[0]
                              for z in whitened]
                def remove_frequency_free(A):
                    a = A.reshape(2,shape[0],shape[1],-1).copy()
                    for f, Q in enumerate(band_bases):
                        z = a[:,f].reshape(2*shape[1],-1)
                        a[:,f] = (z-Q@(Q.T@z)).reshape(2,shape[1],-1)
                    return a.reshape(A.shape)
                external,singular_n = svd_basis(remove_frequency_free(geometry))
                def P(A):
                    z = remove_frequency_free(A)
                    return z-external@(external.T@z)
                rank = sum(b.shape[1] for b in band_bases)+external.shape[1]
            else:
                matrix = np.hstack([(whitened*f[:,None,None]).reshape(-1,whitened.shape[-1])
                                    for f in spec.T])
                N = np.column_stack([geometry,np.vstack((matrix.real,matrix.imag))])
                Q,singular_n = svd_basis(N)
                rank = Q.shape[1]
                def P(A):
                    return A-Q@(Q.T@A)
            min_ang = np.linalg.svd(P(U),compute_uv=False)[-1]
            proj_exact = P(exact)
            results[key] = {
                'nuisance_columns': int(active.sum())*spec.shape[1]+geometry.shape[1],
                'rank':rank,'rows':int(W.shape[0]),
                'min_angle_deg':float(np.rad2deg(np.arcsin(np.clip(min_ang,0,1)))),
                'singular_nuisance_min':float(singular_n[-1]),
                'weak_projected_singular':np.linalg.svd(P(W),compute_uv=False).tolist(),
                'known_core_finite_projected_d':float(np.linalg.norm(proj_exact)),
                'known_core_projected_original_units':float(np.linalg.norm(
                    (proj_exact[:len(proj_exact)//2]+1j*proj_exact[len(proj_exact)//2:])
                    .reshape(shape)*noise[:,None]/np.sqrt(2)))}
            if bounded:
                allsp = np.vstack((spec.real,spec.imag))/np.sqrt(len(ALL))
                _, sqrt_s, vectors = np.linalg.svd(allsp,full_matrices=False)
                normalized = spec @ (vectors.T/sqrt_s)
                physical = np.hstack([(whitened*f[:,None,None]).reshape(-1,whitened.shape[-1])
                                      for f in normalized.T])
                bounded_form = np.column_stack([geometry,np.vstack((physical.real,physical.imag))])
                unbounded_coeff = lstsq(bounded_form,exact,cond=1e-8,lapack_driver='gelsy')[0]
                n_spectral_modes = normalized.shape[1]
                # Inner box of a common 0.25 RMS physical sphere at each bilinear center.
                # Bound geometry individually in the actual derivative units (1 mm for the first three).
                # Bath columns each represent 0.01 relative dielectric.
                bound = np.r_[1., 1., 1., 4.1, 3.3,
                              np.full(bounded_form.shape[1]-5,.25/np.sqrt(n_spectral_modes))]
                limited = lsq_linear(bounded_form,exact,bounds=(-bound,bound),
                                     lsq_solver='lsmr',lsmr_tol=1e-5,tol=1e-5,max_iter=40)
                equilibrated = bounded_form*bound
                def objective(x):
                    residual = equilibrated@x-exact
                    return .5*np.dot(residual,residual), equilibrated.T@residual
                refined=minimize(objective,limited.x/bound,jac=True,method='L-BFGS-B',
                                 bounds=[(-1.,1.)]*len(bound),options={'maxiter':1200,'gtol':1e-7})
                best = refined.x*bound if refined.fun <= objective(limited.x/bound)[0] else limited.x
                residual = exact-bounded_form@best
                dual = exact@residual - .5*np.dot(residual,residual) - np.sum(
                    bound*np.abs(bounded_form.T@residual))
                coeff_norm = lambda x: np.linalg.norm(x[5:].reshape(n_spectral_modes,-1),axis=0)
                results[key]['bounded_local_compensation']={
                    'residual_d':float(np.linalg.norm(residual)),
                    'dual_certified_residual_lower_d':float(np.sqrt(max(0,2*dual))),
                    'refinement_status':int(refined.status),
                    'optimizer_status':int(limited.status),
                    'optimizer_optimality':float(limited.optimality),
                    'median_center_required_spectral_rms_unbounded':float(np.median(coeff_norm(unbounded_coeff))),
                    'peak_center_required_spectral_rms_unbounded':float(np.max(coeff_norm(unbounded_coeff))),
                    'peak_center_spectral_rms_bounded':float(np.max(coeff_norm(best))),
                    'unbounded_geometry_mm_bath_001':unbounded_coeff[:5].tolist(),
                    'bounded_geometry_mm_bath_001':best[:5].tolist(),
                    'interpretation':'inner box in shared 0.25 physical spectral-RMS sphere, local signed linear model',
                }
                if sphere:
                    results[key]['bounded_physical_sphere']=physical_sphere_distances(
                        bounded_form,exact,bound[:5],n_spectral_modes)
        output[name]={'noise_by_band':noise.tolist(),'known_core_finite_unprojected_d':float(np.linalg.norm(exact)),
                      'center_count':int(active.sum()),'same_space_all_arms':True,'methods':results}
    return {'offline_development_only':True,'dev_id':tag,'view':output}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('public','private','output'):
        p.add_argument(key, type=Path)
    p.add_argument('--wide',action='store_true')
    p.add_argument('--bounded',action='store_true')
    p.add_argument('--sphere',action='store_true')
    a = p.parse_args()
    labels = json.loads((a.private/'labels.json').read_text())
    groups = [[x for x in labels if x['host_index'] == h] for h in ((3,) if a.wide else (0,1,3))]
    result = []
    rng = np.random.default_rng(202612022)
    rng.integers(2**62,size=2)
    dev_specimens = [specimen(rng, p, True) for p in range(4)]
    for group in groups:
        tag, twin = [next(x['id'] for x in group if x['positive'] == condition) for condition in (True, False)]
        result.append(audited_case(tag, twin, a.public, a.private, dev_specimens[group[0]['host_index']],a.wide,a.bounded,a.sphere))
    a.output.write_text(json.dumps(result, indent=2)+'\n')
