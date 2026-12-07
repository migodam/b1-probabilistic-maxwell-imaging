"""Equal-time passive two-port check of serial-load compensation and tail separation."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares

import network as rf


HERE = Path(__file__).resolve().parent
DEFAULT_RAW = HERE.parents[1] / '.artifacts/port_maxwell_adaptive_20261208/circuit'
SEED = 2026120827
LABELS = ('uncompensated', 'fixed', 'adaptive')
IDENTITY = np.eye(2)
TRIANGLE = np.triu_indices(2)
SERIES = np.array([.55, 1.65])[:, None, None] * np.diag([.80, 1.22])
BRIDGE = .17 * IDENTITY + (.20 + .27j) * np.array([[1., -1.], [-1., 1.]])
Z0 = np.array([[1.04 + .18j, .061 - .025j], [.061 - .025j, 1.18 - .17j]])
BASE_SIGMA = rf.SIGMA_40MS / np.sqrt(24.)


def specimens():
    """The chosen cases cover mixed successes, saturation and near-invisibility."""
    return (
        ('moderate_shift', [1.50+.65j, .14+.16j, 1.75-.72j], 'shared', 1., (.005, 8.)),
        ('reactive_scalar_mode', [1+2j, 0., 1.50+.42j], 'shared', 1., (.005, 8.)),
        ('strong_off_diagonal', [.85+2.80j, .20+1.70j, 1.40-2.10j], 'unshared', 1., (.005, 8.)),
        ('large_reactance', [1.10+5.0j, .48+2.72j, .95+4.05j], 'unshared', 1., (.005, 8.)),
        ('low_impedance_saturation', [.049+.014j, .012+.002j, .066-.016j], 'shared', 1., (.005, 8.)),
        ('mixed_sign_coupling', [2.50-.67j, -.86+.72j, .40+2.10j], 'unshared', 1., (.005, 8.)),
        ('nearly_dark_feed', [1.85+1.15j, .19-.22j, .77-.48j], 'shared', .005, (.005, 8.)),
        ('coarse_board', [.12+.08j, .05+.015j, .21-.06j], 'shared', 1., (.52, .52)),
    )


def matrix(values):
    a, b, c = values
    return np.array([[a, b], [b, c]], dtype=complex)


def reim(value):
    a = np.asarray(value)
    return np.stack((a.real, a.imag), axis=-1).tolist()


def relative(result, reference):
    return float(np.linalg.norm(result-reference) / np.linalg.norm(reference))


def floor(value):
    return float(np.linalg.eigvalsh((value+value.conj().T)/2)[0])


@contextmanager
def board(step, limit):
    previous = rf.SHUNT_STEP, rf.MAX_BRANCH
    rf.SHUNT_STEP, rf.MAX_BRANCH = step, limit
    try:
        yield
    finally:
        rf.SHUNT_STEP, rf.MAX_BRANCH = previous


def raw_z_coordinates(z):
    ell = np.linalg.cholesky(z.real)
    return np.r_[np.log(ell[0, 0]), ell[1, 0], np.log(ell[1, 1]), z.imag[TRIANGLE]]


def impedance(parameters):
    a, b, c = np.exp(parameters[0]), parameters[1], np.exp(parameters[2])
    z = matrix([a*a, a*b, b*b+c*c]) + 1j * matrix(parameters[3:])
    tangent = np.array([matrix([2*a*a, a*b, 0]), matrix([0, a, 2*b]), matrix([0, 0, 2*c*c]),
                        *(1j*rf.matrix_basis(2))])
    return z, tangent


def final_gls(chart, loads, series, comp, bridge, waves, sigma, z0):
    """Two feasible GLS updates on raw waves. Neither update reads pilot samples."""
    clock = perf_counter()
    remarks = []
    seeds = [z0]
    for index in (1, 0):
        try:
            delta = chart.inverse(waves[index]) - comp[index]
            physical = rf.positive_series_root(delta, series[index])
            if np.linalg.norm(physical, 2) < 100:
                seeds.append(physical)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            remarks.append(str(exc))

    def residual_and_jac(parameters):
        z, dz = impedance(parameters)
        inputs, dif = rf.science_inputs(z, series, comp, bridge, dz)
        predicted, differential = rf.predict(chart, inputs, dif)
        errors = rf.pack((predicted - waves) / sigma[5:, None, None])
        columns = (rf.independent(differential).transpose(0, 2, 1) / sigma[5:, None, None]).reshape(-1, len(parameters))
        return errors, np.concatenate((columns.real, columns.imag), axis=0)

    visited = 0
    lower = np.array([-7., -15., -7., -25., -25., -25.])
    upper = np.array([3.4, 15., 3.4, 25., 25., 25.])
    candidates = [np.clip(raw_z_coordinates(z), lower+1e-7, upper-1e-7) for z in seeds]
    selected = min(candidates, key=lambda p: np.linalg.norm(residual_and_jac(p)[0]))
    try:
        anchor_root = rf.leverage_root(chart, loads, sigma[0])
        for _ in range(2):
            inputs = rf.science_inputs(impedance(selected)[0], series, comp, bridge)
            derivative = rf.real_jacobian(rf.chart_jacobian(chart, inputs) / sigma[5:, None, None])
            transfer = solve_triangular(anchor_root.T, derivative.T, lower=True).T
            factor = cholesky(np.eye(len(transfer)) + transfer @ transfer.T, lower=True)

            def solve_whitened(parameters, index):
                return solve_triangular(factor, residual_and_jac(parameters)[index], lower=True)

            fit = least_squares(lambda p: solve_whitened(p, 0), selected,
                                jac=lambda p: solve_whitened(p, 1), bounds=(lower, upper),
                                max_nfev=45, ftol=2e-8, xtol=2e-8, gtol=2e-8, x_scale='jac')
            selected = fit.x
            visited += fit.nfev
        z_hat = impedance(selected)[0]
        fit_whitened_rms = float(np.linalg.norm(fit.fun) / np.sqrt(len(fit.fun)/2))
        active = bool(np.any(abs(upper-selected)<1e-4) or np.any(abs(selected-lower)<1e-4))
        return z_hat, {'status': int(fit.status), 'reason': str(fit.message), 'seeds': len(seeds),
                       'unsuitable_seed_messages': remarks, 'calls': int(visited), 'clipped': active,
                       'whitened_rms': fit_whitened_rms, 'seconds': perf_counter()-clock}
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return impedance(selected)[0], {'status': -2, 'reason': str(exc), 'seeds': len(seeds),
                                        'unsuitable_seed_messages': remarks, 'calls': int(visited),
                                        'clipped': False, 'whitened_rms': None, 'seconds': perf_counter()-clock}


def simulate(index, spec, repeats):
    name, terms, condition, attenuation, hardware_bounds = spec
    target_z = matrix(terms)
    actual_rel = relative(target_z, Z0)
    assert floor(target_z) > 0 and .45 <= actual_rel <= 5.2
    ideal, loads = rf.standards(2)
    cap_times, _, cap_sigma, _ = rf.scan_schedule(2, False)
    fine_times, pilot_time, fine_sigma, pilot_sigma = rf.scan_schedule(2, True)
    sigmas = (cap_sigma, cap_sigma, fine_sigma)
    window_factor = float(np.sqrt(cap_times.sum()/fine_times.sum()))
    background_feed, background_shunt, target_feed, target_shunt = rf.hardware(2, 1., [SEED, index, 5], condition)
    nominal = rf.Chart(-attenuation**2*IDENTITY, attenuation*np.sqrt(2)*IDENTITY,
                       IDENTITY + np.linalg.inv(Z0))
    background = rf.exact_chart(Z0, attenuation*background_feed, background_shunt)
    true_chart = rf.exact_chart(target_z, attenuation*target_feed, target_shunt)
    empty_clean = rf.sym(background.apply(loads))
    anchors_clean = rf.sym(true_chart.apply(loads))
    outcomes = []
    arrays = {key: [] for key in ('empty_waves','pilot_anchors','pilot_waves','pilot_estimates',
                                 'anchor_noise','science_noise','anchors','science','clean_science','compensation',
                                 'fitted_z','selected_anchors','fallback','final_status')}

    with board(*hardware_bounds):
        for rep in range(repeats):
            rng = np.random.default_rng(np.random.SeedSequence([SEED,index,rep,17]))
            empty_waves = empty_clean + BASE_SIGMA*rf.wave_noise(rng,2,5)
            frame_b, empty_report = rf.calibrate(ideal, loads, empty_waves, BASE_SIGMA, nominal)
            try:
                fixed, fixed_report = rf.choose_compensations(Z0, SERIES, loads, frame_b, cap_sigma[0], cap_sigma[5:])
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                fixed, fixed_report = rf.choose_compensations(Z0, SERIES, loads, nominal, cap_sigma[0], cap_sigma[5:])
                fixed_report['background_board_fallback'] = True
            pilot_clock = perf_counter()
            pilot_anchor = anchors_clean + pilot_sigma*rf.wave_noise(rng,2,5)
            pilot_frame, pilot_report = rf.calibrate(ideal,loads,pilot_anchor,pilot_sigma,frame_b)
            pilot_input = rf.series_delta(target_z,SERIES[1]) + fixed[1]
            pilot_clean = rf.sym(true_chart.apply(pilot_input))
            pilot_wave = pilot_clean + pilot_sigma*rf.wave_noise(rng,2)[0]
            error = None
            try:
                if pilot_report['fallback']:
                    raise ValueError('pilot chart did not identify a finite standard map')
                z1 = rf.positive_series_root(pilot_frame.inverse(pilot_wave)-fixed[1],SERIES[1])
                adaptive, adaptive_report = rf.choose_compensations(z1,SERIES,loads,pilot_frame,fine_sigma[0],fine_sigma[5:])
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                z1, adaptive, adaptive_report, error = Z0.copy(), fixed.copy(), fixed_report.copy(), str(exc)
            pilot_wall_seconds = perf_counter()-pilot_clock
            eps_a, eps_s = rf.wave_noise(rng,2,5), rf.wave_noise(rng,2,3)
            outcomes_one, fit_values, all_anchors, all_waves, all_clean, chosen = [], [], [], [], [], []
            compensations = (np.zeros_like(fixed), fixed, adaptive)
            for method, sigma, comp in zip(LABELS, sigmas, compensations, strict=True):
                anchor_waves = anchors_clean + sigma[0] * eps_a
                science_clean = rf.sym(true_chart.apply(rf.science_inputs(target_z,SERIES,comp,BRIDGE)))
                waves = science_clean + sigma[5:, None, None]*eps_s
                norm = max(np.linalg.norm(w,2) for w in np.concatenate((anchors_clean,science_clean)))
                assert norm < 1. and (method == 'uncompensated' or min(map(floor,comp))>0)
                fit_clock = perf_counter()
                precise_chart, precise_report = rf.calibrate(ideal,loads,anchor_waves,sigma[0],frame_b)
                z_fit, diagnostic = final_gls(precise_chart,loads,SERIES,comp,BRIDGE,waves,sigma,Z0)
                fit_seconds = perf_counter()-fit_clock
                try:
                    metrics = rf.calibration_metrics(target_z,SERIES,comp,BRIDGE,true_chart,loads,sigma[0],sigma[5:])
                    if not all(np.isfinite(list(group.values())).all() for group in metrics.values()):
                        raise ValueError('nonfinite local noise audit')
                    for group in metrics.values():
                        scale = window_factor if method == 'adaptive' else 1.
                        group.update({f'{label}_at_full_time': group[label]*scale for label in
                                      ('wave_rms_factor','wave_max_factor','z_max_factor')})
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    metrics = {'failure': str(exc)}
                target_inputs = rf.science_inputs(target_z,SERIES,comp,BRIDGE)
                picked = ([-1,-1] if method=='uncompensated' else
                          (fixed_report if method=='fixed' else adaptive_report)['anchors'])
                distances = None if picked[0]<0 else [float(np.linalg.norm(target_inputs[i]-loads[k],2)) for i,k in enumerate(picked)]
                outcomes_one.append({'method':method,'metrics':metrics,'board_anchors':picked,
                                     'true_anchor_distances':distances,'exact_wave_norm_max':float(norm),
                                     'min_compensation_conductance':min(map(floor, comp)),
                                     'precise_chart_fallback':bool(precise_report['fallback']),
                                     'z_gls_relative':relative(z_fit,target_z),'z_gls_absolute':float(np.linalg.norm(z_fit-target_z)),
                                     'gls':diagnostic,'post_scan_fit_seconds':fit_seconds})
                fit_values.append(z_fit)
                all_anchors.append(anchor_waves)
                all_waves.append(waves)
                all_clean.append(science_clean)
                chosen.append(picked)

            keys = ('empty_waves','pilot_anchors','pilot_waves','pilot_estimates','anchor_noise','science_noise',
                    'anchors','science','clean_science','compensation','fitted_z','selected_anchors','fallback','final_status')
            values = (empty_waves,pilot_anchor,pilot_wave,z1,eps_a,eps_s,all_anchors,all_waves,all_clean,compensations,
                      fit_values,chosen,bool(error),[a['gls']['status'] for a in outcomes_one])
            for key,value in zip(keys,values,strict=True):
                arrays[key].append(value)
            outcomes.append({'repeat':rep,'pilot_relative_error':relative(z1,target_z),'pilot_fallback_reason':error,
                             'pilot_chart_fallback':bool(pilot_report['fallback']),
                             'background_chart_fallback':bool(empty_report['fallback']),
                             'background_board_fallback':fixed_report.get('background_board_fallback',False),
                             'pilot_processing_seconds':pilot_wall_seconds,'methods':outcomes_one})

    return {'id':name,'target_impedance':reim(target_z),'relative_to_nominal':actual_rel,'min_real_z_eigenvalue':floor(target_z),
            'rf_condition':condition,'voltage_transmission':attenuation,'branch_step':hardware_bounds[0],
            'branch_ceiling':hardware_bounds[1],'outcomes':outcomes}, \
        dict(**{key:np.asarray(value) for key,value in arrays.items()},z_target=target_z,true_chart=true_chart.matrix(),
             clean_anchor=anchors_clean,clean_empty=empty_clean)


def passivity_checks():
    z = 1 + 2j
    delta = 1/(z+1) - 1/z
    np.testing.assert_allclose(delta, (1+3j)/20, atol=1e-15)
    finite_rank = []
    for m in [1., 3., 10., 30., 100.]:
        u = np.array([[.6,1j*m],[1j*m,.6]])
        target = np.linalg.inv(u)
        change = rf.series_delta(target,np.diag([.8,0.]))
        expected = m*m / (1/.8+.6)
        np.testing.assert_allclose(change[1,1].real,expected,rtol=1e-12)
        assert floor(target) > 0
        finite_rank.append({'coupling_m':m,'strict_loss_z':floor(target),'required_y22':float(change[1,1].real),
                            'required_uniform_ground':float(np.linalg.eigvalsh(change.real)[-1])})
    protection = []
    series = np.array([[1.,.22],[.22,1.7]])
    anchor = np.array([[.008,.002],[.002,.013]])
    root = np.linalg.cholesky(series)
    rng = np.random.default_rng(SEED+89)
    for m in [.05,.2,1.,2.5]:
        coefficient = (np.sqrt(m+1)-np.sqrt(m))**2/(2*m+1)
        t = np.sqrt(m*(m+1)+(2*m+1)*np.sqrt(m*(m+1)))
        required = coefficient*np.linalg.inv(series)
        extremal = (m+1j*t)*series
        empirical = rf.series_delta(extremal,series).real
        np.testing.assert_allclose(empirical,required,rtol=1e-13,atol=1e-14)
        g = max(0.,np.linalg.eigvalsh(required-anchor)[-1])
        maximum_ratio = -np.inf
        for _ in range(48):
            loss = .20*rng.normal(size=(2,2))
            x = rng.normal(size=(2,2))
            noncommuting = m*series+loss@loss.T+1j*(x+x.T)
            change = rf.series_delta(noncommuting,series).real
            maximum_ratio = max(maximum_ratio,np.linalg.eigvalsh(root.T@change@root)[-1]/coefficient)
        assert maximum_ratio < 1.+1e-12
        protection.append({'m':m,'t_star':float(t),'c_minimum':float(coefficient),'matrix_error':relative(empirical,required),
                           'minimum_uniform_ground':float(g),
                           'noncommuting_trial_count':48,'largest_sampled_fraction_of_bound':float(maximum_ratio),
                           'min_eigenvalue_at_ground':floor(anchor+g*IDENTITY-empirical),
                           'min_eigenvalue_0p001_below':floor(anchor+(g-.001)*IDENTITY-empirical),
                           'min_eigenvalue_0p001_above':floor(anchor+(g+.001)*IDENTITY-empirical)})
    limiting = []
    for eps in [.2,.05,.01,.001]:
        z = eps**3+1j*eps
        limiting.append({'epsilon':eps,'strict_loss':z.real,'conductance_difference':(1/(1+z)-1/z).real})
    a, q = 3., 2.
    rad = a-np.sqrt(a*a-q)
    estimated, actual = (a-1)/2,(np.sqrt(a*a-q)-1)/2
    return {'scalar_negative_ground':{'z':reim(1+2j),'s':1.,'d':reim(delta),'compensation':reim(-delta)},
            'rank_one_no_uniform_bound':finite_rank,'positive_definite_uniform_bound':protection,
            'm_zero_approach':limiting,'sqrt_input_perturbation_tight':{'a':a,'q':q,'root_radius':float(rad),
                'strictly_passive_z_in_both_cases':[float(estimated),float(actual)],
                'exact_z_error':float(estimated-actual),'bound_on_z_error':float(rad/2)}}


def finite_variance_example():
    anchors = np.arange(3,dtype=float)
    u_j = 1/(3+anchors)
    menu = np.array([0.,.5,1.5,2.,2.5])
    readings = []
    for y in menu:
        x = -.5+y
        u = 1/(3+x)
        ell = np.array([np.prod((u-u_j[np.arange(3)!=j])/(u_j[j]-u_j[np.arange(3)!=j])) for j in range(3)])
        own = 1+ell@ell
        dz = -.75*2*u*u
        readings.append({'compensation':float(y),'x':float(x),'anchor_distance':float(abs(x-1)),
                         'lagrange_coefficients':ell.tolist(),'raw_wave_variance':float(own),
                         'impedance_variance':float(own/dz**2)})
    nearest = min(readings,key=lambda a:a['anchor_distance'])
    best = min(readings,key=lambda a:a['raw_wave_variance'])
    best_z = min(readings,key=lambda a:a['impedance_variance'])
    assert nearest['compensation'] != best['compensation']

    _, loads = rf.standards(2)
    z = matrix(specimens()[2][1])
    nominal = rf.exact_chart(z,.90*IDENTITY,.02*IDENTITY)
    _, _, sd, _ = rf.scan_schedule(2,False)
    selector, selector_note = rf.choose_compensations(z,SERIES,loads,nominal,sd[0],sd[5:])
    qr = rf.leverage_root(nominal,loads,sd[0])
    readings_matrix = []
    delta = np.stack([rf.series_delta(z,s) for s in SERIES])
    for i in range(len(loads)):
        for j in range(len(loads)):
            if i==j:
                continue
            c = np.stack([rf.shunt_bank(loads[m]-delta[k]) for k,m in enumerate((i,j))])
            tg = rf.real_jacobian(rf.chart_jacobian(nominal,delta+c) / sd[5:7,None,None])
            transfer = solve_triangular(qr.T,tg.T,lower=True).T
            readings_matrix.append({'anchors':[i,j],'trace_penalty':float(np.linalg.norm(transfer)**2),
                                    'maximum_penalty':float(np.linalg.norm(transfer,2)**2),
                                    'projected_distance':float(np.linalg.norm(delta+c-loads[[i,j]]))})
    menus = {metric:min(readings_matrix,key=lambda e:e[metric]) for metric in
             ('trace_penalty','maximum_penalty','projected_distance')}
    assert selector_note['anchors']==menus['trace_penalty']['anchors']
    return {'complete_scalar_calibration':{'anchors':anchors.tolist(),'q':3.,'equal_anchor_and_science_variance':1.,
                'nearest_compensation':nearest,'minimum_raw_wave_variance':best,
                'minimum_impedance_variance':best_z,'all_menu_rows':readings},
            'two_port_distinct_anchor_menu':{'entries':readings_matrix,'minima':menus,
                                               'selected_actual_compensation':reim(selector)}}


def low_transmission_limit():
    first = matrix(specimens()[1][1])
    second = matrix(specimens()[3][1])
    assignment = rf.choose_compensations(Z0,SERIES,rf.standards(2)[1],rf.exact_chart(Z0,.9*IDENTITY,.02*IDENTITY),
                                         rf.scan_schedule(2,False)[2][0],rf.scan_schedule(2,False)[2][5:])[0]
    _, loads = rf.standards(2)
    _, _, _, sigma = rf.scan_schedule(2,True)
    values = []
    for tau in [1.,.1,.01,.001]:
        pilots = []
        for z in [first,second]:
            physical = rf.exact_chart(z,.90*tau*IDENTITY,.02*IDENTITY)
            states = np.concatenate((loads,(rf.series_delta(z,SERIES[1])+assignment[1])[None]))
            pilots.append(rf.pack(physical.apply(states)))
        kl = float(np.linalg.norm(pilots[0]-pilots[1])**2/sigma**2)
        values.append({'voltage_transmission_multiplier':tau,'pilot_KL':kl,'pinsker_tv_upper':min(1.,np.sqrt(kl/2))})
    return values


def tail_study():
    """Use actual complex Schur wave derivatives and eliminate calibration first."""
    pattern = np.array([[.44,.13],[.13,.27]])
    line = .92 * np.diag(np.exp(1j*np.array([.08,.22])))
    _, loads = rf.standards(2)
    _, _, std, _ = rf.scan_schedule(2,False)

    def remove(columns, nuisance):
        left, singular, _ = np.linalg.svd(nuisance,full_matrices=False)
        rank = int(np.sum(singular>1e-10*singular[0])) if len(singular) else 0
        basis = left[:,:rank]
        return columns-basis@(basis.T@columns),rank

    def information(frequencies, dispersion, leaks, free_tail=False):
        blocks = []
        for nu in frequencies:
            u = np.linalg.inv(Z0)+.20*pattern
            shape = pattern if dispersion=='same_shape' else (1+2.8j*(1/nu-nu))*pattern
            tail = .04*IDENTITY+.25*shape
            assert floor(tail)>0
            chart = rf.exact_chart(np.linalg.inv(u+tail),line,.02*IDENTITY)
            loaded, material_tangents, tail_tangents = [],[],[]
            for depth, leak in zip(SERIES,leaks,strict=False):
                visible = u+leak*tail
                left = np.linalg.inv(IDENTITY+visible@depth)
                loaded.append(rf.sym(left@visible-visible))

                def transform(delta):
                    return left@delta@left.T-delta

                material_tangents.append(transform(pattern)[None])
                directions = rf.matrix_basis(2)
                directions = np.concatenate((directions,1j*directions)) if free_tail else shape[None]
                tail_tangents.append(leak*transform(directions))
            count = len(loaded)
            weights = std[5:5+count]
            loaded = np.stack(loaded)
            wave = chart.apply(loaded)
            assert max(np.linalg.norm(y,2) for y in wave)<1
            anchor_j = rf.chart_jacobian(chart,loads)/std[0]
            loaded_j = rf.chart_jacobian(chart,loaded)/weights[:,None,None]
            columns_calibration = rf.real_jacobian(np.concatenate((anchor_j,loaded_j)))

            def wave_columns(tangents):
                _, jd = rf.predict(chart,loaded,np.stack(tangents))
                tensor = rf.independent(jd).transpose(0,2,1)/weights[:,None,None]
                flat = np.concatenate((np.zeros((len(loads),3,tensor.shape[-1])),tensor)).reshape(-1,tensor.shape[-1])
                return np.concatenate((flat.real,flat.imag),axis=0)

            block = (wave_columns(material_tangents),columns_calibration,wave_columns(tail_tangents))
            blocks.append(block)
        m_stacked,n_stacked = [],[]
        ranks = []
        for i,(m,c,n) in enumerate(blocks):
            m0,r = remove(m,c)
            n0,_ = remove(n,c)
            if free_tail:
                n0 = np.pad(n0,((0,0),(i*n0.shape[1],(len(blocks)-i-1)*n0.shape[1])))
            m_stacked.append(m0)
            n_stacked.append(n0)
            ranks.append(r)
        m,n = np.concatenate(m_stacked),np.concatenate(n_stacked)
        projected,rank = remove(m,n)
        known = float(np.linalg.norm(m)**2)
        profiled = float(np.linalg.norm(projected)**2)
        ratio = profiled/known
        return {'frequencies':list(frequencies),'dispersion':dispersion,'leakage_fractions':list(leaks),
                'calibration_ranks':ranks,'tail_rank':rank,'free_per_frequency_tail':free_tail,
                'fisher_known':known,'fisher_profiled':profiled,'remaining_ratio':ratio,
                'worst_sd_factor':None if ratio<1e-12 else 1/np.sqrt(ratio),
                'gamma':float(np.sqrt(max(0.,1-ratio)))}

    dispersion_cases = [information(f,d,[1.]) for f in [[1.],[1.,1.12]] for d in ('same_shape','lc_parallel')]
    dispersion_cases.append(information([1.,1.12],'lc_parallel',[1.],free_tail=True))
    actual_dual_attachment = [information([1.],'lc_parallel',[v,1.]) for v in (.1,.2,.5)]
    ideal_check = []
    for v in (.1,.2,.5):
        tau = np.array([1.,v])/(1+v)
        m,n = np.sqrt(tau)[:,None],(np.sqrt(tau)*[v,1.])[:,None]
        projected,_ = remove(m,n)
        measured = float(np.linalg.norm(m)/np.linalg.norm(projected))
        expected = (1+v)/(1-v)
        np.testing.assert_allclose(measured,expected,rtol=1e-13)
        ideal_check.append({'lambda_1':v,'lambda_2':1.,'net_time_fractions':tau.tolist(),
                            'equal_information_factor':measured,'formula':expected})
    return {'with_physical_complex_raw_wave_jacobians':dispersion_cases,
            'two_real_series_settings_with_unequal_sensitivities':actual_dual_attachment,
            'equal_information_critical_values':ideal_check}


def save_figure(result, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = ['Moderate shift','Reactive mode','Cross coupling','High reactance',
             'Low impedance','Mixed coupling','Near-dark feed','Coarse bank']
    fig, axes = plt.subplots(1,2,figsize=(12.1,4.5),layout='constrained')
    pos = np.arange(len(names))
    colors = ('#596579','#a64531','#116c7a')
    for i,(key,color) in enumerate(zip(LABELS,colors,strict=True)):
        groups = [row['methods'][key] for row in result['conditions']]
        for ax,stat in zip(axes,([g['local']['series']['wave_max_factor_at_full_time'] for g in groups],
                                 [g['gls_relative'] for g in groups]),strict=True):
            if any(a['median'] is None for a in stat):
                raise RuntimeError('Cannot plot a missing first-order audit')
            center = np.array([a['median'] for a in stat])
            hi = np.array([a['q90'] for a in stat])
            ax.errorbar(pos+(i-1)*.22,center,yerr=[np.zeros_like(center),hi-center],
                        fmt='o',linestyle='none',capsize=2.4,color=color,label=key.capitalize())
    for ax in axes:
        ax.set_yscale('log')
        ax.set_xticks(pos,names,rotation=38,ha='right')
        ax.grid(axis='y',alpha=.25)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].axhline(1.5,color='#444444',alpha=.8,linestyle=':',linewidth=1.5)
    axes[0].set_ylabel('Worst raw-wave standard-deviation factor')
    axes[0].set_title('Two series states, equal-time reference')
    axes[1].set_ylabel('Relative complex impedance error')
    axes[1].set_title('Final original-wave GLS')
    axes[1].legend(frameon=False,loc='upper left',fontsize=9)
    fig.savefig(path,dpi=175,facecolor='white')
    plt.close(fig)


def complete_summary(result, path, plot, raw):
    result['tail_information'] = tail_study()
    result['passivity'] = passivity_checks()
    for case in result['conditions']:
        attempts = json.loads((raw/f'{case["id"]}_attempts.json').read_text())
        with np.load(raw/f'{case["id"]}.npz',allow_pickle=False) as archive:
            sigma = archive['precise_sigmas']
            precise = (archive['science']-archive['clean_science'])/sigma[None,:,5:,None,None]
            markers = (archive['anchors']-archive['clean_anchor'][None,None])/sigma[None,:,0,None,None,None]
            np.testing.assert_allclose(precise,np.broadcast_to(archive['science_noise'][:,None],precise.shape),rtol=0,atol=5e-12)
            np.testing.assert_allclose(markers,np.broadcast_to(archive['anchor_noise'][:,None],markers.shape),rtol=0,atol=5e-12)
        fit_errors = np.array([[x['z_gls_relative'] for x in row['methods']] for row in attempts])
        series_audits = [row['methods'][2]['metrics']['series']['wave_max_factor_at_full_time']
                         for row in attempts if 'series' in row['methods'][2]['metrics']]
        timing = np.array([row['pilot_processing_seconds'] for row in attempts])
        available_fine_time = result['schedules'][1]['precise_net_integral_seconds']
        case.update({
            'adaptive_strictly_better_final_gls_counts': {
                'versus_uncompensated':int(np.sum(fit_errors[:,2]<fit_errors[:,0])),
                'versus_fixed':int(np.sum(fit_errors[:,2]<fit_errors[:,1])),
            },
            'adaptive_two_series_wave_max_at_most_1p5_full_time':int(np.sum(np.array(series_audits)<=1.5)),
            'pilot_fallback_reasons':dict(Counter(row['pilot_fallback_reason'] for row in attempts
                                                 if row['pilot_fallback_reason'] is not None)),
            'pilot_processing_seconds_q90':float(np.quantile(timing,.90)),
            'pilot_processing_seconds_max':float(timing.max()),
            'worst_extra_sd_multiplier_if_deducting_pilot_compute':float(
                np.sqrt(available_fine_time/(available_fine_time-timing.max()))
            ) if timing.max()<available_fine_time else None,
        })
    path.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    save_figure(result,plot)


def aggregate(rows):
    def distribution(values):
        a = np.asarray(values)
        return {'count':len(a), 'median':float(np.median(a)) if len(a) else None,
                'q90':float(np.quantile(a,.9)) if len(a) else None,
                'max':float(a.max()) if len(a) else None}

    answer = {}
    for method in LABELS:
        group = [x for sample in rows for x in sample['methods'] if x['method']==method]
        local = {}
        for setup in ['series','all']:
            local[setup] = {key:distribution([x['metrics'][setup][key] for x in group if setup in x['metrics']])
                            for key in ('wave_rms_factor','wave_max_factor','z_max_factor','z_rms_sd',
                                        'wave_rms_factor_at_full_time','wave_max_factor_at_full_time','z_max_factor_at_full_time')}
        answer[method] = {'gls_relative':distribution([x['z_gls_relative'] for x in group]),
                          'gls_absolute':distribution([x['z_gls_absolute'] for x in group]),
                          'final_failures':sum(x['gls']['status']<=0 for x in group),
                          'precise_fallbacks':sum(x['precise_chart_fallback'] for x in group),
                          'fit_boundary_hits':sum(x['gls']['clipped'] for x in group),
                          'successful_local_audits':sum('all' in x['metrics'] for x in group),
                          'local':local}
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=32)
    parser.add_argument('--raw',type=Path,default=DEFAULT_RAW)
    parser.add_argument('--summary',type=Path,default=HERE/'circuit_results.json')
    parser.add_argument('--plot',type=Path,default=HERE/'circuit_comparison.png')
    parser.add_argument('--finish-summary',action='store_true',help='Recompute only the tail check and plot from saved repeats.')
    args = parser.parse_args()
    if args.repeats<1:
        parser.error('repeats must be positive')
    if args.finish_summary:
        complete_summary(json.loads(args.summary.read_text()),args.summary,args.plot,args.raw)
        return
    started = perf_counter()
    args.raw.mkdir(parents=True,exist_ok=True)
    absolute, operations, trials = [], [], []
    for index,spec in enumerate(specimens()):
        case, arrays = simulate(index,spec,args.repeats)
        np.savez_compressed(args.raw/f'{case["id"]}.npz',**arrays,z0=Z0,series=SERIES,bridge=BRIDGE,
                            ideal_anchors=rf.standards(2)[0],actual_anchors=rf.standards(2)[1],methods=LABELS,
                            precise_sigmas=np.stack((rf.scan_schedule(2,False)[2],)*2+(rf.scan_schedule(2,True)[2],)),
                            pilot_sigma=rf.scan_schedule(2,True)[3])
        raw_outcomes = case.pop('outcomes')
        (args.raw/f'{case["id"]}_attempts.json').write_text(json.dumps(raw_outcomes,allow_nan=False,indent=2)+'\n')
        case['pilot_fallbacks'] = sum(row['pilot_fallback_reason'] is not None for row in raw_outcomes)
        case['pilot_wall_seconds_median'] = float(np.median([row['pilot_processing_seconds'] for row in raw_outcomes]))
        case['methods'] = aggregate(raw_outcomes)
        absolute.extend(raw_outcomes)
        trials.append(case)
        print(case['id'],case['relative_to_nominal'],case['pilot_fallbacks'],
              [round(case['methods'][m]['gls_relative']['median'],5) for m in LABELS],flush=True)
    for adaptive in (False, True):
        t,p,noise,ps=rf.scan_schedule(2,adaptive)
        operations.append({'adaptive':adaptive,'dwell_per_drive':[float(v) for v in t],
                           'precise_net_integral_seconds':float(2*np.sum(t)),
                           'pilot_total_seconds':float(12*p+6*(rf.SWITCH_SECONDS+2*rf.DRIVE_SECONDS)) if adaptive else 0.,
                           'pilot_noise':ps,'precise_noise_per_state':noise.tolist()})
    result={'scope':'Independent two-port simulated networks, no full-wave targets, instrument data, or component tolerances.',
            'repeats_per_specimen':args.repeats,'seed':SEED,'conditions':trials,'overall':aggregate(absolute),
            'time_budget_s':rf.TIME_BUDGET,'pilot_share':rf.PILOT_SHARE,'schedules':operations,
            'pilot_policy':'The first stage only selects physically implemented shunt settings. Final fits use the independent precise waves.',
            'wall_clock_scope':'The nominal 16 s covers switching and integration. Record synchronous pilot computation separately.',
            'passivity':passivity_checks(),'variance_minimization':finite_variance_example(),
            'near_zero_transmission_limit':low_transmission_limit(),'wall_seconds':perf_counter()-started}
    complete_summary(result,args.summary,args.plot,args.raw)


if __name__ == '__main__':
    main()
