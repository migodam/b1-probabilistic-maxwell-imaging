"""Score shared wideband sign branches from original complex waves and real covariance."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, cholesky, orth, solve_triangular
from scipy.optimize import brentq
from scipy.special import ndtr


HERE = Path(__file__).resolve().parent
SIGMA = 2e-4
OLD_GATE = 5 * np.sqrt(2)  # Prior required five complex RMS, with circular noise.
GROUND = np.array([0., .55, 1.55])


def real_vector(x):
    flat = np.asarray(x).reshape(-1)
    return np.r_[flat.real, flat.imag]


def real_covariance(proper_cov):
    r = np.asarray(proper_cov)
    return .5 * np.block([[r.real, -r.imag], [r.imag, r.real]])


def mvn_scores(observations, means, covariance):
    """Actual real-Gaussian GLS for fixed raw-wave means and a common positive covariance.

    observations: real vectors (sample, coordinate); means: (branch, coordinate).
    Coordinate order for complex input is all real parts, then all imaginary parts.
    """
    lower = cholesky(covariance, lower=True)
    observations = np.atleast_2d(observations)
    return np.stack([np.sum(solve_triangular(lower, (observations - mu).T, lower=True)**2, axis=0)
                     for mu in np.atleast_2d(means)], axis=-1)


def contrast_certificate(delta, covariance, nuisance=None):
    """Unit-noise matched direction, optionally perpendicular to a known nuisance subspace."""
    n = len(delta)
    lower = cholesky(covariance, lower=True)
    white = solve_triangular(lower, real_vector(delta), lower=True)
    if nuisance is not None and np.size(nuisance):
        basis = orth(solve_triangular(lower, nuisance, lower=True))
        white -= basis @ (basis.T @ white)
    distance = np.linalg.norm(white)
    if distance < 1e-12:
        return dict(real_distance=0., per_disk_support=0., disk_limit=0., isolation_db=None)
    raw_axis = solve_triangular(lower.T, white / distance, lower=False)
    per_disk_support = np.sum(np.hypot(raw_axis[:n], raw_axis[n:]))
    limit = max(0., (distance - OLD_GATE) / (2 * per_disk_support))
    return dict(real_distance=float(distance), per_disk_support=float(per_disk_support),
                disk_limit=float(limit), isolation_db=float(-20*np.log10(limit)) if limit else None)


def bridge(freq_ghz, resistor=120., inductance_nh=.50, ron=5., coff_pf=.10):
    omega = 2 * np.pi * np.asarray(freq_ghz) * 1e9
    common_z = resistor - 1j * omega * inductance_nh * 1e-9
    return 50 / (common_z + ron), 50 / (common_z + 1j/(omega * coff_pf*1e-12))


def load(u, y):
    a = u[..., 0, 0]
    b = u[..., 0, 1]
    d = u[..., 1, 1] + .7
    return a + y - (b-y)**2/(d+y)


def anchored_wave(relative, anchor):
    g1, g2 = GROUND[1:]
    a0, a1, a2 = np.moveaxis(anchor, -1, 0)
    numerator = relative * (g1-g2) * (a1-a0)
    denominator = (relative-g2) * g1 * (a1-a2)
    return (a0*denominator - a2*numerator) / (denominator-numerator)


def build_waves(u, on, off, feed):
    """Actual fixed-feed states and branches refitted to identical OFF plus three scalar anchors."""
    m_off, m_on = load(u, off), load(u, on)
    rho = m_on - m_off
    anchors = np.stack([feed(m_off[1] + g) for g in GROUND], axis=-1)
    predictions = feed(m_off[1] + rho)
    np.testing.assert_allclose(predictions, anchored_wave(rho, anchors), atol=3e-14)
    native_waves = np.stack([*[feed(m_off + g) for g in GROUND], feed(m_on)], axis=-1)
    aligned_waves = np.concatenate([np.broadcast_to(anchors, (*rho.shape, 3)), predictions[..., None]], axis=-1)
    jac = []
    for j in range(3):
        ratio = [(predictions - anchors[..., k]) / (anchors[..., j] - anchors[..., k])
                 for k in range(3) if k != j]
        jac.append(np.prod(ratio, axis=0))
    jac = np.stack(jac, axis=-1)
    return native_waves, aligned_waves, rho, jac


def anchor_covariances(jac, correlation):
    """Independent wave states, correlated and proper Gaussian frequency noise within each state."""
    state_cov = [SIGMA**2 * correlation * (1 + j @ j.conj().T) for j in jac]
    half_diff = (state_cov[0] - state_cov[1]) / 2
    eigen, vec = np.linalg.eigh(half_diff)
    upper = (state_cov[0] + state_cov[1]) / 2 + (vec * abs(eigen)) @ vec.conj().T
    return [real_covariance(c) for c in state_cov], real_covariance(upper)


def common_offset(n):
    return block_diag(np.ones((n, 1)), np.ones((n, 1)))


def independent_disk_threshold(delta, covariance):
    """Exact separable convex distance for one complex disk per tone and per hypothesis."""
    n = len(delta)
    var = np.diag(covariance)[:n]
    np.testing.assert_allclose(covariance, np.diag(np.r_[var, var]), rtol=2e-12, atol=1e-18)
    def robust_real_distance(a):
        return float(np.linalg.norm(np.maximum(abs(delta) - 2*a, 0.)/np.sqrt(var)))
    if robust_real_distance(0.) <= OLD_GATE:
        return dict(disk_limit=0., isolation_db=None)
    limit = brentq(lambda a: robust_real_distance(a)-OLD_GATE, 0., np.max(abs(delta))/2, xtol=1e-16)
    return dict(disk_limit=limit, isolation_db=-20*np.log10(limit),
                surviving_tones_at_threshold=(np.flatnonzero(abs(delta)>2*limit)+1).tolist(),
                distances_at_isolation={str(db):robust_real_distance(10**(-db/20)) for db in (80,70,65,60,55,50)})


def synthetic_repeats(native, aligned, rho, jac, correlation, seed, repeats=4096):
    """Tests share the existing material. No repeat counts as a new specimen."""
    rng = np.random.default_rng(seed)
    k = len(correlation)
    raw_cov = real_covariance(SIGMA**2*np.kron(correlation, np.eye(4)))
    root = cholesky(raw_cov, lower=True)
    proper_cov, _ = anchor_covariances(jac, correlation)
    means = np.stack([real_vector(x) for x in native])
    raw_sep = float(np.linalg.norm(solve_triangular(root, means[1] - means[0], lower=True)))
    counts, ratios, empirical = [], [], []
    for branch in (0, 1):
        draw = rng.standard_normal((repeats, 2*k*4)) @ root.T
        scores = mvn_scores(draw + means[branch], means, raw_cov)
        counts.append(int(np.sum(np.argmin(scores, axis=1) == branch)))
        noise = (draw[:, :4*k] + 1j*draw[:, 4*k:]).reshape(-1, k, 4)
        observed = aligned[branch][None] + noise
        residual = observed[..., 3] - anchored_wave(rho[branch], observed[..., :3])
        coords = np.concatenate([residual.real, residual.imag], axis=1)
        empirical.append(np.cov(coords.T))
        empirical_rms = np.sqrt(np.diag(empirical[-1]))
        predicted_rms = np.sqrt(np.diag(proper_cov[branch]))
        ratios.append([float((empirical_rms/predicted_rms).min()),
                       float((empirical_rms/predicted_rms).max())])
    return dict(draws_per_branch=repeats, exact_fixed_feed_raw_real_distance=raw_sep,
                exact_pair_error=float(ndtr(-raw_sep/2)), correct=counts,
                anchor_empirical_to_first_order_coordinate_sd=ratios), proper_cov, np.array(empirical)


def use_archived_feed(root):
    path = root / 'research/port_maxwell_loaded_parity_20261206/run.py'
    spec = importlib.util.spec_from_file_location('archived_scalar_rf', path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.rf_wave


def phase_witness(ghz, on, off, old_gap):
    # Matched lossless line, round-trip delay 1/(6 GHz); reciprocal matched pad gives .8 amplitude factor.
    delay = np.exp(2j*np.pi*ghz/6)
    def feed(y):
        return .8*delay*(1-y)/(1+y)
    def build(b):
        u = np.broadcast_to(np.array([[[.7, -b], [-b, .8]], [[.7, b], [b, .8]]])[:, None],
                            (2, len(ghz), 2, 2))
        return build_waves(u, on, off, feed)
    def mismatch(b):
        _, align, _, _ = build(b)
        return abs(align[1, 0, 3] - align[0, 0, 3]) - old_gap
    b = brentq(mismatch, 1e-8, .35)
    native, aligned, rho, jac = build(b)
    delta = aligned[1, :, 3] - aligned[0, :, 3]
    _, cov = anchor_covariances(jac, np.eye(len(ghz)))
    stats = contrast_certificate(delta, cov, common_offset(len(ghz)))
    limits = {}
    for db in (60, 55, 50):
        limits[str(db)] = float(min(1., stats['disk_limit'] / (10**(-db/20))))
    return dict(cross_admittance=b, min_eigenvalue_resistive_load=float(np.linalg.eigvalsh([[.7,b],[b,.8]])[0]),
                matched_one_way_delay_ps=1e12/(12e9), base_gap=float(abs(delta[0])),
                raw_gaps_per_frequency=abs(delta).tolist(), projected=stats, max_residual_fraction_for_db=limits,
                thresholds_db={str(beta):stats['isolation_db'] + 20*np.log10(beta) for beta in (.5,.25,.15)},
                ordinary=contrast_certificate(delta,cov)), (native, aligned, rho, jac, cov)


def coupled_certificate(ghz):
    # Two adjacent traces with reciprocal mutual inductance. Coupling induces a third effective port pair.
    incidence = np.array([[1., 0.], [-1., 1.], [0., -1.]])
    L = np.array([[.60, .20], [.20, .80]]) * 1e-9
    zres = np.diag([90., 160.])
    Ron = np.diag([4., 7.])
    Coff = np.diag([.12, .18]) * 1e-12
    standard, effective = [], []
    for freq in ghz:
        omega = 2*np.pi*freq*1e9
        common = zres - 1j*omega*L
        on = 50 * incidence @ np.linalg.inv(common + Ron) @ incidence.T
        off = 50 * incidence @ np.linalg.inv(common + 1j*np.linalg.inv(Coff)/omega) @ incidence.T
        effective.append(on-off)
        standard.append(2*np.eye(3) + on - off)
    effective, standard = np.array(effective), np.array(standard)
    eye = np.eye(3)
    def cayley(y):
        return np.linalg.solve(eye+y, eye-y)
    def svec(y):
        return np.r_[np.diag(y), np.sqrt(2)*y[np.triu_indices(3,1)]]
    raw = np.array([svec(cayley(y)) for y in standard])
    freq_sd = np.linspace(.001,.002,len(ghz))
    sd = np.tile(np.repeat(freq_sd, 6), 2)
    direction = np.sin(np.arange(len(sd)) + .21)
    direction /= np.linalg.norm(direction)
    corr = np.eye(len(sd)) + .60*np.outer(direction,direction)
    cov = sd[:, None] * corr * sd[None]
    lower = cholesky(cov,lower=True)
    gamma = np.array([2 / np.linalg.norm(eye+y,2)**2 for y in standard])/(freq_sd*np.sqrt(1.60))
    cases = []
    for sign in ((1,-1,1),(1,1,-1),(1,-1,-1)):
        sign = np.asarray(sign)
        signed = sign[:, None] * standard * sign[None, :]
        trial = np.array([svec(cayley(y)) for y in signed])
        raw_d2 = float(np.linalg.norm(solve_triangular(lower,real_vector(raw-trial),lower=True))**2)
        cut = np.array([sum(abs(y[i,j])**2 for i,j in ((0,1),(0,2),(1,2)) if sign[i]!=sign[j])
                        for y in effective])
        frob_d2 = np.sum(abs(standard-signed)**2,axis=(1,2))
        err = float(np.max(abs(frob_d2 - 8*cut)))
        bound = float(8*np.dot(gamma**2, cut))
        assert err < 1e-12 and raw_d2 + 1e-12 >= bound
        cases.append(dict(sign=sign.tolist(), squared_raw_distance=raw_d2, rigorous_lower_bound=bound,
                          squared_cut_formula_error=err))
    return dict(cases=cases, induced_non_nominal_edge_abs=abs(effective[:,0,2]).tolist(),
                min_eigenvalue_mutual_inductance_nh=float(np.linalg.eigvalsh(L)[0]*1e9),
                min_passive_readout_eig=float(min(np.linalg.eigvalsh((s+s.conj().T)/2)[0] for s in standard)),
                gamma=gamma.tolist()), (standard, effective, cov)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parents[2])
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    old_data = json.loads((args.root/'research/port_maxwell_bridge_graph_20261207/evidence.json').read_text())
    old, = [d for d in old_data['scalar_rf_replay']['cases'] if d['ron_ohm']==5 and d['coff_pf']==.1]
    gap, old_sigma = old['raw_gap'], SIGMA * old['anchor_kappa']
    repeats = []
    for n in (1, 6, 30, 1000000):
        for correlation in (0.,.5,.95,1.):
            effective_n = n / (1 + (n-1)*correlation)
            allowance = (gap - 5*old_sigma/np.sqrt(effective_n))/2
            repeats.append(dict(tones=n, covariance_correlation=correlation, effective_tones=effective_n,
                                coherent_disk_limit=float(allowance), isolation_db=float(-20*np.log10(allowance))))
    with np.load(args.out/'te_port_spectra.npz') as z:
        impedances = z['z']
        ghz, geometries = z['frequency_ghz'], z['geometry']
    on, off = bridge(ghz)
    feed = use_archived_feed(args.root)
    evidence, arrays = {}, dict(frequency_ghz=ghz, y_on=on, y_off=off)
    for g, name in enumerate(geometries):
        both = [build_waves(np.linalg.inv(z[g]), on, off, feed) for z in impedances]
        native, aligned, rho, jac = both[1]
        delta = aligned[1,:,3] - aligned[0,:,3]
        comparison = {}
        for index, correlation in enumerate((0.,.7,.97)):
            corr = (1-correlation)*np.eye(len(ghz)) + correlation*np.ones((len(ghz),len(ghz)))
            _, cov = anchor_covariances(jac, corr)
            mc, first_order, empirical = synthetic_repeats(native, aligned, rho, jac, corr, 2318 + 21*g + index)
            comparison[str(correlation)] = dict(anchored=contrast_certificate(delta,cov),
                shared_offset_profiled=contrast_certificate(delta,cov,common_offset(len(ghz))), simulation=mc)
            if correlation == 0:
                comparison[str(correlation)]['exact_per_tone_disk'] = independent_disk_threshold(delta,cov)
            arrays[f'{name}_rho{index}_conservative_real_cov'] = cov
            arrays[f'{name}_rho{index}_branch_linear_real_cov'] = first_order
            arrays[f'{name}_rho{index}_branch_empirical_real_cov'] = empirical
        coarse = both[0][1]
        grid = abs(coarse - aligned)
        native_grid = abs(both[0][0] - native)
        coarse_same_observed_anchors = anchored_wave(both[0][2], aligned[1, :, :3])
        shifts = abs(coarse_same_observed_anchors - aligned[:, :, 3])
        hardware_delta_lower = np.maximum(abs(delta) - shifts.sum(axis=0), 0.)
        _, independent_cov = anchor_covariances(jac, np.eye(len(ghz)))
        combined = independent_disk_threshold(hardware_delta_lower, independent_cov)
        contrast_grid = abs((coarse[1,:,3]-coarse[0,:,3]) - delta)
        evidence[str(name)] = dict(raw_gaps_per_frequency=abs(delta).tolist(),
            grid_wave_max_over_raw_sigma=float(grid.max()/SIGMA),
            native_grid_wave_max_over_raw_sigma=float(native_grid.max()/SIGMA),
            same_anchors_mesh_wave_shift_max_over_raw_sigma=float(shifts.max()/SIGMA),
            isolation_if_observed_mesh_shift_is_each_branch_error_radius=combined,
            grid_gap_error_over_raw_sigma=(contrast_grid/SIGMA).tolist(),
            legacy_complex_rms_ratio_single=(abs(delta)/(SIGMA*np.max(np.sqrt(1+np.sum(abs(jac)**2,axis=-1)),axis=0))).tolist(),
            cases=comparison)
        arrays[f'{name}_native_raw'] = np.array([a[0] for a in both])
        arrays[f'{name}_anchor_aligned_raw'] = np.array([a[1] for a in both])
        arrays[f'{name}_predicted_anchor_derivative'] = jac
    phase, phase_arrays = phase_witness(ghz,on,off,gap)
    for key, arr in zip(('native','aligned','relative','anchor_jacobian','covariance'),phase_arrays,strict=True):
        arrays['passive_delay_'+key] = arr
    coupled, coupled_arrays = coupled_certificate(ghz)
    for key, arr in zip(('standard','effective','covariance'),coupled_arrays,strict=True):
        arrays['coupled_'+key] = arr
    data = dict(arithmetic_reduction_db={str(x):old['residual_isolation_db_lower_limit']-x for x in (70,60,55,50)},
                old_single_tone=old, single_tone_coherent_repetitions=repeats,
                fully_coherent_infinite_thermal_independent_db=float(-20*np.log10(gap/2)), te=evidence,
                passive_delay_line_example=phase, coupled_board_example=coupled,
                passivity_of_contrast_counterexample=dict(frequency_ghz=1e-9/(2*np.pi*np.sqrt(1e-9*1e-12)),
                    re_delta_y=float((50/(25-1j*np.sqrt(1e-9/1e-12)) - 50/20).real)))
    (args.out/'wave_evidence.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(args.out/'original_waves.npz', **arrays)


if __name__ == '__main__':
    main()
