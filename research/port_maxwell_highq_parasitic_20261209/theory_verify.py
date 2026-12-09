"""Verify two/three-load observability and the material-aware link bounds in THEORY_ZH.md."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, norm, solve, svdvals


HERE = Path(__file__).resolve().parent


def passive_network(rng, size, margin=.68):
    raw = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    raw = (raw + raw.T) / 2
    return margin * raw / norm(raw, 2)


def codes(states, count):
    return np.asarray(list(product(range(states), repeat=count)), int)


def pair_codes(m):
    zero = np.zeros(m, dtype=int)
    rows = [zero.copy()]
    for i in range(m):
        for s in (1, 2):
            row = zero.copy()
            row[i] = s
            rows.append(row)
    for i, j in combinations(range(m), 2):
        for s, t in product((1, 2), repeat=2):
            row = zero.copy()
            row[i], row[j] = s, t
            rows.append(row)
    return np.stack(rows)


def reflection(states, code):
    return np.diag(states[np.arange(len(code)), code])


def q_loaded(block, gamma):
    return solve(np.eye(len(gamma)) - gamma @ block, gamma)


def wave(scattering, nactive, gamma):
    b = scattering[:nactive, nactive:]
    return scattering[:nactive, :nactive] + b @ q_loaded(scattering[nactive:, nactive:], gamma) @ b.T


def chart(scattering, nactive, baseline):
    b, d = scattering[:nactive, nactive:], scattering[nactive:, nactive:]
    inv = solve(np.eye(len(d)) - baseline @ d, np.eye(len(d)))
    return wave(scattering, nactive, baseline), b @ inv, d @ inv


def unchart(f, v, t, baseline):
    inv = solve(np.eye(len(t)) + baseline @ t, np.eye(len(t)))
    d, b = t @ inv, v @ inv
    a = f - b @ q_loaded(d, baseline) @ b.T
    return np.block([[a, b], [b.T, d]])


def two_state_orbit(scattering, nactive, states, scalings):
    baseline = np.diag(states[:, 0])
    f, v, t = chart(scattering, nactive, baseline)
    delta = states[:, 1] - states[:, 0]
    r, q = np.diag(scalings), np.diag(1 / delta)
    return unchart(f, v @ r, q - r @ (q - t) @ r, baseline)


def identify_one(changes, delta):
    """Fit two rank-one matrices proportional to 1/(1/delta - t)."""
    y, z = changes
    a, b = 1 / delta
    difference = y - z
    denom = np.vdot(difference, difference)
    if denom.real < 1e-28:
        raise ValueError("The conditional port column is unobservable at this baseline.")
    t = np.vdot(difference, a * y - b * z) / denom
    return t, (a - t) * y


def recover(scattering, nactive, states, observe=None):
    zero = np.zeros(len(states), int)
    m = len(zero)
    if observe is None:
        observe = lambda gamma: wave(scattering, nactive, gamma)
    observed = {tuple(row): observe(reflection(states, row)) for row in pair_codes(m)}

    def single(fixed, i):
        base = observed[tuple(fixed)]
        changes = []
        for k in (1, 2):
            row = fixed.copy()
            row[i] = k
            changes.append(observed[tuple(row)] - base)
        return identify_one(changes, states[i, 1:] - states[i, 0])

    t = np.zeros((m, m), dtype=complex)
    columns, outer = [], []
    for i in range(m):
        t[i, i], matrix = single(zero, i)
        j = int(np.argmax(abs(np.diag(matrix))))
        columns.append(matrix[:, j] / np.sqrt(matrix[j, j]))
        outer.append(matrix)
    v = np.stack(columns, axis=1)
    for i, j in combinations(range(m), 2):
        trials = []
        for k in (1, 2):
            fixed = zero.copy()
            fixed[j] = k
            try:
                conditional_t, conditional_outer = single(fixed, i)
            except ValueError:
                continue
            d = 1 / (states[j, k] - states[j, 0]) - t[j, j]
            h2 = d * (conditional_t - t[i, i])
            cross = np.outer(v[:, i], v[:, j]) + np.outer(v[:, j], v[:, i])
            difference = conditional_outer - outer[i] - h2 / d**2 * outer[j]
            trials.append((norm(conditional_outer), d * np.vdot(cross, difference) / np.vdot(cross, cross)))
        if not trials:
            raise ValueError("Both conditional drives vanish.")
        t[i, j] = t[j, i] = max(trials, key=lambda row: row[0])[1]
    estimate = unchart(observed[tuple(zero)], v, t, np.diag(states[:, 0]))
    held = np.diag(np.linspace(.14, .61, m) * np.exp(.75j))
    prediction_error = norm(wave(estimate, nactive, held) - wave(scattering, nactive, held))
    # This sign alignment uses the known network only for offline verification.
    aligned = min(norm(estimate - g[:, None] * scattering * g[None, :]) / norm(scattering)
                  for signs in product((-1., 1.), repeat=m) for g in [np.r_[np.ones(nactive), signs]])
    return float(aligned), float(prediction_error)


def network_tangent(s, nactive, states, book):
    n = len(s)
    i, j = np.triu_indices(n)
    p, q = np.triu_indices(nactive)
    b, d = s[:nactive, nactive:], s[nactive:, nactive:]
    rows = []
    for code in book:
        h = np.vstack((np.eye(nactive), q_loaded(d, reflection(states, code)) @ b.T))
        x = h[i[:, None], p] * h[j[:, None], q]
        x += (i != j)[:, None] * h[j[:, None], p] * h[i[:, None], q]
        rows.append(x.T)
    return np.vstack(rows)


def complex_rank(matrix):
    singular = svdvals(matrix)
    return int(np.count_nonzero(singular > singular[0] * 1e-10))


def identification_test(rng, nactive, m, small):
    n = nactive + m
    s = passive_network(rng, n)
    states = np.array([-.71 + .06j, .12 - .2j, .66 + .1j])[None, :] * np.exp(
        .22j * rng.normal(size=(m, 1)))
    baseline = reflection(states, np.zeros(m, int))
    scales = 1 + .035 * (rng.normal(size=m) + 1j * rng.normal(size=m))
    second = two_state_orbit(s, nactive, states, scales)
    binary = codes(2, m) if small else pair_codes(m)
    if not small:
        binary = binary[np.max(binary, axis=1) <= 1]
    binary_gap = max(norm(wave(s, nactive, reflection(states, c)) -
                          wave(second, nactive, reflection(states, c))) for c in binary)
    ternary = codes(3, m) if small else pair_codes(m)
    ternary_gap = max(norm(wave(s, nactive, reflection(states, c)) -
                           wave(second, nactive, reflection(states, c))) for c in ternary)
    net_rank = complex_rank(network_tangent(s, nactive, states, binary))
    rank3 = complex_rank(network_tangent(s, nactive, states, ternary))
    branch, held = recover(s, nactive, states)
    result = dict(active=nactive, hidden=m, network_complex_parameters=n*(n+1)//2,
                  binary_codewords=len(binary), ternary_codewords=len(ternary),
                  direct_cross_rank=int(np.linalg.matrix_rank(s[:nactive, nactive:])),
                  baseline_column_norm_min=float(min(np.linalg.norm(chart(s, nactive, baseline)[1], axis=0))),
                  first_network_norm=float(norm(s, 2)), second_network_norm=float(norm(second, 2)),
                  network_relative_distance=float(norm(s-second)/norm(s)),
                  binary_max_wave_gap=float(binary_gap), ternary_max_wave_gap=float(ternary_gap),
                  binary_complex_nullity=n*(n+1)//2-net_rank, ternary_complex_rank=rank3,
                  three_state_reconstruction_relative_error_mod_sign=branch,
                  new_load_absolute_error=held)
    if not small:
        short = rng.integers(0, 3, size=(20, m))
        result["short_ternary_complex_ranks"] = {
            str(k): complex_rank(network_tangent(s, nactive, states, short[:k])) for k in (10, 15, 20)}
    assert norm(second, 2) < 1 and binary_gap < 1e-12 and ternary_gap > 1e-5
    assert result["binary_complex_nullity"] == m and result["ternary_complex_rank"] == n*(n+1)//2
    assert branch < 2e-9 and held < 1e-11
    return result


def link_test(rng):
    """Compare the order-r round-trip forecasts with exact multi-return material spectra."""
    nactive, hidden, nparam = 2, 4, 10
    n = nactive + hidden
    s = passive_network(rng, n, margin=.8)
    b, d = s[:nactive, nactive:], s[nactive:, nactive:]
    perturbations = np.stack([passive_network(rng, n, .06) for _ in range(nparam)])
    i, j = np.triu_indices(nactive)
    envelope = norm(perturbations.reshape(nparam, -1), 2)
    states = np.tile(np.array([-.7 + .15j, .06 - .23j, .6 + .15j]), (hidden, 1))
    book = rng.integers(0, 3, size=(15, hidden))
    gamma = [reflection(states, c) for c in book]
    exact, identity_gaps, measurement_gaps = [], [], []
    q0 = q_loaded(d, gamma[0])
    ident = np.eye(hidden)
    for g in gamma:
        qk = q_loaded(d, g)
        difference = solve(ident - g @ d, g - gamma[0]) @ solve(ident - d @ gamma[0], ident)
        identity_gaps.append(norm(qk-q0-difference))
        measurement_gaps.append(norm(wave(s, nactive, g)-wave(s, nactive, gamma[0])-b@difference@b.T))
        h = np.vstack((np.eye(nactive), qk @ b.T))
        exact.append((h.T @ perturbations @ h)[:, i, j].T)
    true = np.vstack(exact)
    true_real = np.vstack((true.real, true.imag))
    # A fixed full-rank whitener includes a correlated receiver error; the
    # effective threshold below is in these same normalized units.
    cov = .7 * np.eye(len(true_real)) + .3 * np.ones((len(true_real), len(true_real)))
    whitening = solve(cholesky(cov, lower=True), np.eye(len(cov)))
    thermal = .022
    scale = .1 * np.sqrt(nparam)
    whitening *= scale / thermal
    exact_singular = svdvals(whitening @ true_real)
    exact_rank = int(np.count_nonzero(exact_singular >= 1.))
    rows = []
    for order in (0, 1, 2, 4):
        approximations, errors = [], []
        for g in gamma:
            dg = d @ g
            qtilde = g @ sum((np.linalg.matrix_power(dg, p) for p in range(order + 1)),
                             start=np.zeros_like(dg))
            residual_bound = norm(g, 2) * norm(np.linalg.matrix_power(dg, order+1), 2) / svdvals(ident-dg)[-1]
            htilde = np.vstack((np.eye(nactive), qtilde @ b.T))
            col_error = residual_bound * norm(b, 2)
            errors.append(envelope * col_error * (2 * norm(htilde, 2) + col_error))
            approximations.append((htilde.T @ perturbations @ htilde)[:, i, j].T)
        approximated = np.vstack(approximations)
        approx_real = np.vstack((approximated.real, approximated.imag))
        forecast_matrix = whitening @ approx_real
        approx_sv = svdvals(forecast_matrix)
        radius = norm(whitening, 2) * norm(errors)
        low = int(np.count_nonzero(approx_sv-radius >= 1.))
        high = int(np.count_nonzero(approx_sv+radius >= 1.))
        realized = float(norm(whitening @ (true_real-approx_real), 2))
        assert low <= exact_rank <= high and realized <= radius+1e-12
        rows.append(dict(order=order, forecast_rank=int(np.count_nonzero(approx_sv >= 1.)),
                         exact_rank=exact_rank, lower_rank=low, upper_rank=high,
                         certified_operator_error=float(radius), observed_operator_error=realized,
                         singular_forecast=approx_sv.tolist()))
    # Equal scalar path magnitudes can yield cancelled and reinforced returns.
    coupling = .20
    blind = coupling * np.array([[1, 1j]])
    bright = coupling * np.array([[1, 1]])
    cancellation = []
    for u in (blind, bright):
        sn = np.block([[np.zeros((1, 1)), u], [u.T, np.zeros((2, 2))]])
        cancellation.append(dict(network_norm=float(norm(sn, 2)), coupling_norm=float(norm(u, 2)),
                                 wave_change=float(norm(wave(sn, 1, .5*np.eye(2))-wave(sn, 1, np.zeros((2, 2)))))))
    assert cancellation[0]["wave_change"] < 1e-15 and cancellation[1]["wave_change"] > .03
    return dict(resolvent_difference_max_error=float(max(identity_gaps)),
                wave_difference_max_error=float(max(measurement_gaps)), closed_bound=rows,
                exact_singular=exact_singular.tolist(), cancellation_pair=cancellation)


def synchronous_test():
    rng = np.random.default_rng(179)
    s = passive_network(rng, 4)
    c, t = np.cos(.47), np.sin(.47)
    rot = np.eye(4)
    rot[2:, 2:] = [[c, -t], [t, c]]
    second = rot.T @ s @ rot
    states = (-.71+.06j, .12-.2j, .66+.1j)
    diff = lambda g: norm(wave(second, 2, g)-wave(s, 2, g))
    sync = max(diff(g * np.eye(2)) for g in states)
    split = diff(np.diag(states[:2]))
    assert sync < 1e-13 and split > 1e-4
    return dict(network_relative_distance=float(norm(second-s)/norm(s)), cross_rank=2,
                three_synchronous_load_max_gap=float(sync), asynchronous_gap=float(split))


def indirect_visibility_test():
    """Full Cartesian rational interpolation can move away from a dark baseline."""
    s = np.array([[.10j, .22, 0], [.22, .10, -.18j], [0, -.18j, .13]], dtype=complex)
    states = np.tile(np.array([0., -.64+.15j, .67-.04j]), (2, 1))
    book = codes(3, 2)

    def monomials(gamma):
        z, w = np.diag(gamma)
        return np.array([1, z, w, z*w])

    nodes = [reflection(states, c) for c in book]
    basis = np.stack([monomials(g) for g in nodes])
    data = np.array([wave(s, 1, g).item() for g in nodes])
    system = np.column_stack((basis, -data[:, None]*basis[:, 1:]))
    coef, _, rank, _ = np.linalg.lstsq(system, data, rcond=1e-13)

    def interpolated(g):
        m = monomials(g)
        return np.array([[(m @ coef[:4]) / (1 + m[1:] @ coef[4:])]])

    virtual = states + np.array([[.18+.05j], [-.09j]])
    branch, gap = recover(s, 1, virtual, interpolated)
    decoupled = s.copy()
    decoupled[1, 2] = decoupled[2, 1] = 0
    changed = decoupled.copy()
    changed[2, 2] += -.02+.03j
    decoupled_gap = max(norm(wave(decoupled, 1, g) - wave(changed, 1, g)) for g in nodes)
    virtual_visibility = norm(chart(s, 1, np.diag(virtual[:, 0]))[1][:, 1])
    assert rank == 7 and branch < 1e-9 and decoupled_gap < 1e-14 and virtual_visibility > 0
    return dict(network_norm=float(norm(s, 2)), measured_cartesian_rows=len(nodes),
                rational_interpolation_matrix_rank=int(rank), direct_second_column=0.,
                virtual_second_column_norm=float(virtual_visibility),
                recovered_network_relative_error_mod_sign=branch, off_grid_prediction_error=gap,
                isolated_port_network_relative_distance=float(norm(changed-decoupled)/norm(decoupled)),
                isolated_port_observation_change=float(decoupled_gap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"theory_verification.json")
    args = parser.parse_args()
    rng = np.random.default_rng(12091206)
    cases = [identification_test(rng, a, b, small) for a, b, small in
             ((1, 3, True), (2, 4, True), (2, 10, False), (4, 8, False))]
    result = dict(seed=12091206, rank_rtol=1e-10, identification=cases,
                  synchronous_counterexample=synchronous_test(), indirect_visibility=indirect_visibility_test(),
                  link=link_test(rng),
                  scope="strictly passive finite reciprocal network witnesses; not Maxwell geometries")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(args.output)


if __name__ == "__main__":
    main()
