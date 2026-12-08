"""Run Fresnel parameterized Maxwell transmission on Colab T4, using online packets only."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from fresnel_dbim import (Calibration, FIT_MHZ, HELD_MHZ, FresnelGeometry,
                         _validate_keys, load_online, save_predictions, wave_number, transverse_dyadic)
from surface import SurfaceSystem, axis_frame, rectangular_ports


CHALLENGE_TARGETS = {'two_cubes_two_spheres':'target-01', 'cube_spheres_two_spheres':'target-03'}
CORE_CASES = ('spheres_common', 'spheres_unit', 'cylinder_free', 'cylinder_fixed')
CASES = (*CORE_CASES, *CHALLENGE_TARGETS)
GROUPS = ('cross_only', 'in_pp', 'in_tp', 'out_pp', 'out_tp')
SPHERE_LOW = np.array([-26, -26, -55, -95, -85, 10, 10, 0, 1.25, 1.25])
SPHERE_HIGH = np.array([26, 26, 55, 95, 85, 35, 35, 20, 7., 7.])
CYL_LOW = np.array([-26, -26, -56, -95, -60, 13, 14, 1.25])
CYL_HIGH = np.array([26, 26, 56, 95, 60, 57, 64, 7.])
FIT_Z = 36.75


def read_packet(folder, case):
    if case == 'spheres_unit':
        # Published preprocessed acquisition, scanner nominal angles, no fitted sphere gains.
        calibration = Calibration({'calibration_id': 'IOP-processed-unit-instrument',
            'observation': 'iop_processed', 'geometry': {'radius_m': 1.796},
            'conjugate_model': True,
            'by_frequency': {str(f): {'gain_pp':[1,0], 'gain_tp':[1,0]}
                             for f in (*FIT_MHZ, *HELD_MHZ)}})
    else:
        calibration = Calibration.load(folder / 'calibration.json')
    if calibration.observation != 'iop_processed':
        raise ValueError('The common-view experiment is on official processed data')
    if case.startswith('cylinder'):
        return calibration, load_online(folder, 'target-02', calibration)
    if case in CHALLENGE_TARGETS:
        return calibration, load_online(folder, CHALLENGE_TARGETS[case], calibration)
    with np.load(folder / 'target-00_fit.npz', allow_pickle=False) as fit:
        if set(fit.files) != {'keys', 'waveform'}:
            raise ValueError('Unexpected TwoSpheres fit packet fields')
        keys, waveform = fit['keys'], fit['waveform']
    with np.load(folder / 'target-00_predict_keys.npz', allow_pickle=False) as requested:
        if set(requested.files) != {'keys'}:
            raise ValueError('TwoSpheres prediction request must contain only keys')
        design = requested['keys']
    _validate_keys(keys)
    _validate_keys(design)
    if tuple(np.unique(keys[:, 0])) != FIT_MHZ or np.any(keys[:,4] != 0) or waveform.shape != (len(keys),):
        raise ValueError('TwoSpheres fit must contain the same 13 official PP frequencies only')
    expected = {(f, 1) for f in FIT_MHZ} | {(f, p) for f in HELD_MHZ for p in (0, 1)}
    grouped, counts = np.unique(design[:, [0, 4]], axis=0, return_counts=True)
    if set(map(tuple, grouped)) != expected or not np.all(counts == 2187):
        raise ValueError('TwoSpheres prediction key groups differ from the common view')
    return calibration, (keys, waveform, design)


def sphere_parameters(x):
    centre = x[:3] * 1e-3
    axis = axis_frame(*x[3:5])[2]
    radii = x[5:7] * 1e-3
    eps = x[8:10]
    sep = (np.sum(radii) + x[7] * 1e-3)
    centers = centre + np.array([-.5, .5])[:, None] * sep * axis
    return centers, radii, eps


def cylinder_parameters(x):
    return x[:3] * 1e-3, axis_frame(*x[3:5]), x[5] * 1e-3, x[6] * 1e-3, x[7]


def sphere_response(shape, k, order, scanner, tx, rx):
    import treams as tm

    centers, radii, eps = shape
    radius, tx_mode = scanner
    spheres = [tm.TMatrix.sphere(order, k, a, [tm.Material(e), tm.Material()])
               for a, e in zip(radii, eps, strict=True)]
    cluster = tm.TMatrix.cluster(spheres, centers)
    direction, polarization = tx
    if tx_mode == 'plane':
        modes = [np.asarray(tm.plane_wave(-u, p.tolist(), k0=k).expand(cluster.basis))
                 for u, p in zip(direction, polarization, strict=True)]
    else:
        from twospheres_source_model import dipole_modes
        cartesian, _ = dipole_modes(k)
        norm = transverse_dyadic(radius, k)
        expansion_by_location = {}
        modes = []
        for u, p in zip(direction, polarization, strict=True):
            key = tuple(u)
            if key not in expansion_by_location:
                pole = tm.SphericalWaveBasis.default(1, positions=[radius*u])
                translation = np.asarray(tm.expand((cluster.basis, pole), ('regular','singular'), k0=k))
                expansion_by_location[key] = translation @ cartesian / norm
            modes.append(expansion_by_location[key] @ p)
    from scipy.linalg import solve
    system = np.asarray(cluster.interaction())
    rhs = np.asarray(cluster) @ np.asarray(modes).T
    coef = solve(system, rhs, check_finite=False)
    receive = -np.asarray(tm.efield(rx, basis=cluster.basis, k0=k, modetype='singular'))[:,2,:]
    return receive @ coef, {'unknowns': len(system), 'coupled_equation_rel': float(
        np.max(np.linalg.norm(system @ coef-rhs, axis=0) / np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)))}


def predict(xp, shape, geometry, calibration, keys, family, refinement, *, audit=False,
            cylinder_system=SurfaceSystem):
    waveform = np.empty(len(keys), dtype=np.complex128)
    diagnostics = {}
    for f in np.unique(keys[:,0]):
        mask = keys[:,0] == f
        selected = keys[mask]
        src, rx, tx_i, rx_i, pol_stride = rectangular_ports(selected, geometry)
        k = wave_number(f)
        scanner = geometry.radius_m, geometry.tx_mode
        if family == 'spheres':
            response, record = sphere_response(shape, k, refinement, scanner, src, rx)
        else:
            state = cylinder_system(xp, shape, refinement, k, scanner, src, rx, audit)
            response, record = xp.asnumpy(state.response), state.metadata
        pol = selected[:,4]
        waveform[mask] = calibration.by_frequency[f].map_wave(
            response[rx_i, tx_i + pol*pol_stride], pol, response[rx_i, tx_i])
        diagnostics[str(f)] = record
    if np.any(~np.isfinite(waveform)):
        raise ArithmeticError('Nonfinite Fresnel transmission prediction')
    return waveform, diagnostics


def estimate_height(keys, measured, conjugate):
    # Independent mirror-phase statistic on fitting PP and the same preregistered grid as prior work.
    value = dict(zip(map(tuple, keys), measured, strict=True))
    signed = 1 if conjugate else -1
    grid = np.arange(-60., 60.01, .25)
    costs = np.zeros_like(grid)
    for f in np.unique(keys[:,0]):
        if f > 5000:
            break
        rows = [(a, p, r) for _, a, p, r, _ in keys[(keys[:,0] == f) & (keys[:,2] < 90)]
                if (f, a, 180-p, r, 0) in value]
        theta = np.deg2rad(np.array([p for _,p,_ in rows]))
        upper = np.array([value[(f,a,p,r,0)] for a,p,r in rows])
        lower = np.array([value[(f,a,180-p,r,0)] for a,p,r in rows])
        phase = np.exp(1j * signed * 2e-3 * wave_number(f) * grid[:,None] * np.cos(theta))
        costs += np.sum(abs(upper-lower*phase)**2, axis=1)
    return float(grid[np.argmin(costs)])


class BudgetElapsed(Exception):
    pass


def write_json(path, value):
    def normalize(obj):
        if isinstance(obj, (np.ndarray, np.generic)):
            return obj.tolist()
        raise TypeError(type(obj).__name__)

    pending = path.with_suffix('.part')
    pending.write_text(json.dumps(value, indent=2, default=normalize, allow_nan=False) + '\n')
    pending.replace(path)


def parameters(family, case, keys, observed, calibration):
    start_height = 0.
    if family == 'spheres':
        lo, hi = SPHERE_LOW, SPHERE_HIGH
        seeds = [np.array([0, 0, 0, angle, 0, r, r, gap, e, e], dtype=float)
                 for angle, r, gap, e in ((0, 19, 5, 3.3), (90, 19, 5, 3.3), (0, 29, 2, 2), (90, 29, 2, 2))]
        delta = np.array([.25]*3 + [.45]*2 + [.22]*3 + [.025]*2)
    else:
        lo, hi = CYL_LOW, CYL_HIGH
        start_height = (FIT_Z if case == 'cylinder_fixed' else
                        estimate_height(keys, observed, calibration.by_frequency[4000].conjugate_model))
        seeds = [np.array([0,0,start_height,angle,0,r,h,e], dtype=float)
                 for angle,r,h,e in ((0,30,32,3.6), (90,30,32,3.6), (0,45,25,2.2), (90,45,25,2.2))]
        delta = np.array([.3]*3 + [.55]*2 + [.32]*2 + [.032])
    active = np.arange(len(lo))
    if case == 'cylinder_fixed':
        active = active[active != 2]
    return lo, hi, seeds, delta, active, start_height


def optimize(xp, family, case, geometry, calibration, keys, observed, budget, directory,
             cylinder_backend, cylinder_system):
    start = perf_counter()
    setup = parameters(family, case, keys, observed, calibration)
    lo, hi, seeds, increments, active, start_height = setup
    build = sphere_parameters if family == 'spheres' else cylinder_parameters
    selected = None
    calls = []
    checkpoint = directory / 'candidate.json'
    # First stage resolves large geometric ambiguity at two legal low frequencies.
    # Common objective uses every unsaturated PP row and all thirteen frequencies.
    stages = [(keys[:,0] <= 4250, 3 if family == 'spheres' else 0, .20),
              (np.ones(len(keys), dtype=bool), 4 if family == 'spheres' else 0, .67),
              (np.ones(len(keys), dtype=bool), 5 if family == 'spheres' else 1, 1.)]
    current = seeds[0]
    for stage, (use, resolution, fraction) in enumerate(stages):
        deadline = start + budget*fraction
        target = observed[use]
        scale = np.linalg.norm(target)
        best_x, best_score = None, np.inf
        cached_x, cached_r = None, None
        full = stage > 0

        def eval_residual(z, track=True):
            nonlocal best_x, best_score, cached_x, cached_r
            if cached_x is not None and np.array_equal(cached_x, z):
                return cached_r
            if perf_counter() > deadline and (best_x is not None or calls):
                raise BudgetElapsed
            candidate = current.copy()
            candidate[active] = z
            before = perf_counter()
            pred, _ = predict(xp, build(candidate), geometry, calibration, keys[use], family, resolution,
                              cylinder_system=cylinder_system)
            now = perf_counter()
            diff = (pred-target)/scale
            residual = np.concatenate((diff.real, diff.imag))
            score = float(np.linalg.norm(residual))
            calls.append({'stage': stage, 'resolution': resolution, 'relative_l2': score,
                          'wall_s': now-before, 'elapsed_s':now-start, 'candidate': bool(track)})
            if track and now <= deadline and score < best_score:
                best_x, best_score = candidate.copy(), score
                if full:
                    write_json(checkpoint, {'case':case, 'x': best_x, 'stage':stage,
                        'cylinder_backend':cylinder_backend,
                        'selected_resolution':resolution, 'fit_relative_l2':best_score,
                        'fit_rows':len(target), 'fit_frequencies_MHz':FIT_MHZ,
                        'calibration_id':calibration.id, 'selected_at_s':now-start,
                        'start_z_mm': start_height, 'fit_budget_s':budget,
                        'forward_evaluations':len(calls), 'budget_completed':False})
                print(json.dumps({'case':case,'stage':stage,'fit_rel':best_score,'s':round(now-start,2)}), flush=True)
            cached_x, cached_r = z.copy(), residual
            return residual

        def jacobian(z):
            initial = eval_residual(z)
            columns = []
            for i, dx in enumerate(increments[active]):
                zz = z.copy()
                step = dx if zz[i]+dx <= hi[active][i] else -dx
                zz[i] += step
                columns.append((eval_residual(zz, track=False)-initial)/step)
            return np.stack(columns, axis=1)

        try:
            if stage == 0:
                for seed in seeds:
                    eval_residual(seed[active])
            start_value = current if best_x is None else best_x
            least_squares(eval_residual, start_value[active], jac=jacobian,
                bounds=(lo[active],hi[active]), x_scale='jac', max_nfev=45 if full else 18,
                ftol=.0003, xtol=.0003, gtol=.00004)
        except BudgetElapsed:
            pass
        if best_x is not None:
            current = best_x
            if full:
                selected = json.loads(checkpoint.read_text())
        if stage == 0 and best_x is None:
            current = seeds[0]
    if selected is None:
        raise ArithmeticError('No all-13-frequency candidate completed within the fitting budget')
    selected.update({'actual_fit_wall_s':perf_counter()-start, 'fit_calls':calls, 'budget_completed':True})
    write_json(checkpoint, selected)
    return selected


def by_group(keys):
    f, pol = keys[:,0], keys[:,4]
    masks = ((np.isin(f,FIT_MHZ)) & (pol == 1), (f == 5250) & (pol == 0),
             (f == 5250) & (pol == 1), (f >= 7500) & (pol == 0), (f >= 7500) & (pol == 1))
    return dict(zip(GROUPS, masks, strict=True))


def relative_gap(test, reference, keys):
    return {label: float(np.linalg.norm((test-reference)[mask]) /
                        max(np.linalg.norm(reference[mask]),1e-30)) for label, mask in by_group(keys).items()}


def run_case(xp, args, case, hardware):
    folder = args.out / case
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'SEALED.json'
    if receipt.exists():
        print(f'{case} already sealed', flush=True)
        return
    calibration, (fit_keys, observed, request) = read_packet(args.online, case)
    family = 'cylinder' if case.startswith('cylinder') else 'spheres'
    cylinder_backend = args.cylinder_backend if family == 'cylinder' else 'dense'
    cylinder_system = SurfaceSystem
    if cylinder_backend == 'cyclic':
        from surface_cyclic import CyclicSurfaceSystem
        cylinder_system = CyclicSurfaceSystem
    geometry = calibration.geometry(1, .16)
    checkpoint = folder / 'candidate.json'
    selected = json.loads(checkpoint.read_text()) if checkpoint.is_file() else None
    if selected and (selected['calibration_id'], selected['fit_budget_s']) != (calibration.id,args.budget):
        raise ValueError('Checkpoint observation or budget changed')
    if selected and selected.get('cylinder_backend','dense') != cylinder_backend:
        raise ValueError('Checkpoint cylinder boundary implementation changed')
    if not selected or not selected.get('budget_completed'):
        selected = optimize(xp, family, case, geometry, calibration, fit_keys, observed, args.budget, folder,
                            cylinder_backend,cylinder_system)
    x = np.asarray(selected['x'])
    shape = sphere_parameters(x) if family == 'spheres' else cylinder_parameters(x)
    selection_order = selected['selected_resolution']
    refinements = ((selection_order, 7, 10) if family == 'spheres' else (0, 1, 2))
    progress = folder / 'convergence_progress.json'
    by_level = json.loads(progress.read_text()) if progress.exists() else {}
    predictions = {}
    start = perf_counter()
    for level in refinements:
        level_key = str(level)
        level_path = folder / f'level_{level}_predictions.npz'
        if level_key in by_level and level_path.exists():
            with np.load(level_path, allow_pickle=False) as saved:
                if not np.array_equal(saved['keys'], request):
                    raise ValueError('Saved convergence prediction keys have changed')
                predictions[level] = saved['waveform']
            continue
        p0 = perf_counter()
        wave, state = predict(xp, shape, geometry, calibration, request, family, level, audit=True,
                              cylinder_system=cylinder_system)
        save_predictions(level_path, request, wave)
        predictions[level] = wave
        replay, train_stats = predict(xp, shape, geometry, calibration, fit_keys, family, level, audit=True,
                                      cylinder_system=cylinder_system)
        by_level[level_key] = {'prediction_wall_s':perf_counter()-p0,
            'fit_relative_l2':float(np.linalg.norm(replay-observed)/np.linalg.norm(observed)),
            'held_state':state, 'fit_state':train_stats}
        write_json(progress, by_level)
    fine = refinements[-1]
    wave = predictions[fine]
    gap = {f'{a}_vs_{b}': relative_gap(predictions[a], predictions[b], request)
           for a,b in zip(refinements[:-1], refinements[1:], strict=True)}
    save_predictions(folder / 'predictions.npz', request, wave)
    if case == 'spheres_common' or case == 'cylinder_fixed':
        # Readout-only finite-distance source sensitivity at the same fitted geometry and transfer.
        dipole_geometry = FresnelGeometry(1,.16,geometry.tx_az_offset_deg,geometry.rx_az_offset_deg,
                                          'dipole',geometry.radius_m)
        finite, _ = predict(xp, shape, dipole_geometry, calibration, request, family, fine,
                            cylinder_system=cylinder_system)
        save_predictions(folder / 'finite_dipole_predictions.npz', request, finite)
        gap['finite_dipole_incidence_vs_plane'] = relative_gap(finite, wave, request)
    write_json(receipt, {**selected, 'family': family, 'shape_SI':shape, 'hardware':hardware,
        'observation':calibration.observation, 'predicted_groups': GROUPS, 'held_request_rows':len(request),
        'acquisition_target':CHALLENGE_TARGETS.get(case, 'target-00' if family == 'spheres' else 'target-02'),
        'geometry_contract':'fixed two-sphere topology challenge' if case in CHALLENGE_TARGETS else 'declared object topology',
        'prediction_level':fine, 'observation_checks':by_level, 'convergence_by_group':gap,
        'prediction_and_audit_wall_s':perf_counter()-start,
        'recorded_forward_audit_wall_s':sum(level['prediction_wall_s'] for level in by_level.values()),
        'instrument_exposure': 'same physical object supplied historical transfer, including prediction frequencies and TP'
            if case == 'spheres_common' else ('unit transfer derived from nominal preprocessed-view convention'
            if case == 'spheres_unit' else 'historical transfer from the distinct sphere standard'),
        'fitted_parameter_names': ('midpoint_x_mm midpoint_y_mm midpoint_z_mm axis_az_deg axis_elev_deg '
              'radius_1_mm radius_2_mm gap_mm epsilon_1 epsilon_2').split() if family == 'spheres' else
              ('centre_x_mm centre_y_mm centre_z_mm axis_az_deg axis_elev_deg radius_mm half_length_mm epsilon').split()})
    print(f'{case} sealed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--budget', type=float, default=210)
    parser.add_argument('--cylinder-backend', choices=('dense','cyclic'), default='dense')
    parser.add_argument('--case', choices=(*CASES,'all','primary','challenge'), default='primary')
    args = parser.parse_args()
    if args.budget <= 0:
        raise ValueError('Budget must be positive')
    import cupy as cp
    result = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],
                            check=True,capture_output=True,text=True)
    hardware = result.stdout.strip()
    if cp.cuda.runtime.getDeviceCount() != 1 or 'T4' not in hardware:
        raise RuntimeError('Fresnel campaign requires a Colab session with a single NVIDIA T4')
    batches = {'all':CORE_CASES, 'primary':('spheres_common','cylinder_free','cylinder_fixed'),
               'challenge':tuple(CHALLENGE_TARGETS)}
    cases = batches.get(args.case,(args.case,))
    for case in cases:
        run_case(cp, args, case, hardware)


if __name__ == '__main__':
    main()
