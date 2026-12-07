"""Replay the bridge cut, sign and RF examples with NumPy."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "port_maxwell_loaded_parity_20261206" / "evidence/scalar_wave_replay.npz"


def propagate_signs(n, edges):
    """Solve exact relative signs. Each edge is (i, j, s_i times s_j)."""
    neighbors = [[] for _ in range(n)]
    for i, j, relative in edges:
        neighbors[i].append((j, relative))
        neighbors[j].append((i, relative))
    signs = np.zeros(n, dtype=int)
    for root in range(n):
        if signs[root]:
            continue
        signs[root] = 1
        queue = [root]
        for i in queue:
            for j, relative in neighbors[i]:
                expected = signs[i] * relative
                if not signs[j]:
                    signs[j] = expected
                    queue.append(j)
                elif signs[j] != expected:
                    raise ValueError("inconsistent cycle of relative signs")
    return signs


def solve_modules(m, q, edges, *, closed, cut=False):
    """Minimize edge costs on adjacent modules. Edges carry (i, j, same, different)."""
    state_count = 1 << q
    states = np.arange(state_count)
    labels = (states[:, None] >> np.arange(q)) & 1
    flags = np.where(states == 0, 1, np.where(states == state_count - 1, 2, 3))
    local = np.zeros((m, state_count))
    between = np.zeros((m, state_count, state_count))
    for i, j, same, different in edges:
        a, p = divmod(i, q)
        b, r = divmod(j, q)
        if a == b:
            local[a] += np.where(labels[:, p] == labels[:, r], same, different)
            continue
        if a == b + 1 or (closed and b == m - 1 and a == 0):
            a, b, p, r = b, a, r, p
        if b != a + 1 and not (closed and a == m - 1 and b == 0):
            raise ValueError("intermodule edges must join successive modules")
        between[a] += np.where(labels[:, p, None] == labels[None, :, r], same, different)

    best_cost, best_bits = np.inf, None
    for first in states[labels[:, 0] == 0]:
        cost = np.full((4, state_count), np.inf)
        cost[flags[first], first] = local[0, first]
        parents = np.full((m, 4, state_count), -1, dtype=int)
        for module in range(1, m):
            candidate = cost[:, :, None] + between[module - 1][None]
            previous_state = np.argmin(candidate, axis=1)
            reduced = np.min(candidate, axis=1) + local[module][None, :]
            cost.fill(np.inf)
            for flag in (1, 2, 3):
                joined = flag | flags
                improves = reduced[flag] < cost[joined, states]
                chosen = states[improves]
                cost[joined[chosen], chosen] = reduced[flag, chosen]
                parents[module, joined[chosen], chosen] = flag * state_count + previous_state[flag, chosen]
        if closed:
            cost += between[-1][:, first]
        if cut:
            cost[:3] = np.inf
        slot = int(np.argmin(cost))
        flag, state = divmod(slot, state_count)
        if cost[flag, state] < best_cost:
            best_cost = float(cost[flag, state])
            path = np.empty(m, dtype=int)
            for module in range(m - 1, 0, -1):
                path[module] = state
                flag, state = divmod(parents[module, flag, state], state_count)
            path[0] = first
            best_bits = labels[path].ravel()
    return best_cost, best_bits


def exhaustive(n, edges, *, cut):
    numbers = 2 * np.arange(int(cut), 1 << (n - 1))
    bits = (numbers[:, None] >> np.arange(n)) & 1
    costs = np.zeros(len(bits))
    for i, j, same, different in edges:
        costs += np.where(bits[:, i] == bits[:, j], same, different)
    return float(np.min(costs))


def layered(m, q, a, local_squared, *, closed):
    for i in range(m):
        for p, r in combinations(range(q), 2):
            yield i * q + p, i * q + r, 0.0, local_squared[i, p, r]
        if closed or i < m - 1:
            for p in range(q):
                yield i * q + p, ((i + 1) % m) * q + p, 0.0, a**2


def sweep_chain(m, q, edge, *, closed):
    sequence = range(m * q)
    for i, j in zip(sequence, sequence[1:]):
        yield i, j, 0.0, edge**2
    if closed:
        yield m * q - 1, 0, 0.0, edge**2


def validate_graphs():
    rng = np.random.default_rng(20261207)
    formula_errors, cut_errors, sync_errors, recovered_errors = [], [], [], []
    for m in (3, 4, 5):
        for q in (2, 3):
            for closed in (False, True):
                for _ in range(6):
                    a = rng.uniform(0.12, 0.48)
                    weights = rng.choice([0, 0.09, 0.17, 0.31], size=(m, q, q))
                    lower = np.tril(weights, -1)
                    local_squared = (lower + lower.swapaxes(-1, -2)) ** 2
                    edges = list(layered(m, q, a, local_squared, closed=closed))
                    reference = np.where(np.arange(m * q) % 3, 1, -1)
                    relative = [(i, j, reference[i] * reference[j]) for i, j, _, weight in edges if weight > 0]
                    propagated = propagate_signs(m * q, relative)
                    assert all(propagated[i] * propagated[j] == parity for i, j, parity in relative)
                    degrees = local_squared.sum(axis=-1)
                    d = degrees.min(axis=1)
                    candidates = [degrees.sum(axis=0).min()]
                    if closed:
                        candidates += [2 * a**2 + min(d), 2 * q * a**2]
                    else:
                        candidates += [a**2 + min(d[0], d[-1]), 2 * a**2 + min(d[1:-1]), q * a**2]
                    expected = min(candidates)
                    value, _ = solve_modules(m, q, edges, closed=closed, cut=True)
                    formula_errors.append(abs(expected - value))
                    edges = [(i, j, 0.0, rng.uniform(0, 0.5)) for i, j, _, _ in edges]
                    value, bits = solve_modules(m, q, edges, closed=closed, cut=True)
                    cut_errors.append(abs(exhaustive(m * q, edges, cut=True) - value))
                    recovered_errors.append(abs(sum(diff for i, j, _, diff in edges if bits[i] != bits[j]) - value))
                    signed = [(i, j, rng.random(), rng.random()) for i, j, _, _ in edges]
                    value, _ = solve_modules(m, q, signed, closed=closed)
                    sync_errors.append(abs(exhaustive(m * q, signed, cut=False) - value))

    exact_topologies = []
    for q in (2, 3):
        for cap in (0.2, 0.4, 0.7):
            edge = min(cap, 0.5)
            for closed in (False, True):
                ways = list(sweep_chain(4, q, edge, closed=closed))
                optimum = (2 if closed else 1) * edge**2
                result, _ = solve_modules(4, q, ways, closed=closed, cut=True)
                assert abs(optimum - result) < 1e-12
                exact_topologies.append(dict(q=q, long_edge_cap=cap, closed=closed, mincut=result))
    discrepancies = {
        "layered_formula": formula_errors,
        "nonuniform_cut_vs_exhaustive": cut_errors,
        "sign_map_vs_exhaustive": sync_errors,
        "cut_backtrack_objective": recovered_errors,
    }
    assert max(max(errors) for errors in discrepancies.values()) < 1e-12
    return {
        "cases_per_check": len(formula_errors),
        "maximum_absolute_discrepancies": {name: max(errors) for name, errors in discrepancies.items()},
        "closed_and_open_optimum_examples_b1": exact_topologies,
    }


def commutant_dimension(matrices, *, skew):
    n = len(matrices[0])
    columns = []
    for i in range(n):
        for j in range(i + 1 if skew else 0, n):
            basis = np.zeros((n, n))
            basis[i, j] = 1
            if skew:
                basis[j, i] = -1
            columns.append(np.concatenate([(mat @ basis - basis @ mat).ravel() for mat in matrices]))
    return int(len(columns) - np.linalg.matrix_rank(np.stack(columns, axis=1)))


def validate_stabilizer():
    m, q = 4, 2
    n = m * q
    eye = np.eye(n)
    polarization = np.diag(np.tile([1, -1], m))
    label = np.diag(np.arange(1, n + 1))
    split = np.zeros_like(eye)
    for i, j, _, a2 in layered(m, q, 0.3, np.zeros((m, q, q)), closed=True):
        mode = eye[i] - eye[j]
        split += np.sqrt(a2) * np.outer(mode, mode)
    mode = eye[0] - eye[1]
    mixed = split + 0.2 * np.outer(mode, mode)
    dims = {
        "individual_tags_split_linear": commutant_dimension([label, split], skew=False),
        "individual_tags_split_lie": commutant_dimension([label, split], skew=True),
        "individual_tags_connected_linear": commutant_dimension([label, mixed], skew=False),
        "polarization_tags_split_linear": commutant_dimension([polarization, split], skew=False),
        "polarization_tags_split_lie": commutant_dimension([polarization, split], skew=True),
    }
    assert list(dims.values()) == [2, 0, 1, 12, 2]

    rng = np.random.default_rng(32)
    coupling = rng.normal(size=(n, n))
    u = 0.8 * eye + 0.02 * coupling @ coupling.T + 0.04j * (coupling + coupling.T)
    v = u + 0.15 * np.outer(eye[0] + eye[1], eye[0] + eye[1])

    def wave(y):
        return np.linalg.solve(eye + y, eye - y).T

    def alt(y, feed_after_sign):
        return polarization @ wave(polarization @ y @ polarization + feed_after_sign) @ polarization

    split_gap = max(np.max(np.abs(wave(u + y) - alt(u, y))) for y in [0 * eye, eye, 2 * eye, label, split])
    unbridged_target_gap = float(np.max(np.abs(wave(v) - alt(v, 0 * eye))))
    mixed_gap = float(np.linalg.norm(wave(u + mixed) - alt(u, mixed)))
    assert split_gap < 1e-12 and unbridged_target_gap < 1e-12 and mixed_gap > 1e-2
    return {**dims, "standard_split_max_abs_gap": float(split_gap), "target_split_max_abs_gap": unbridged_target_gap,
            "connected_bridge_frobenius_gap": mixed_gap}


def replay_rf(archive):
    with np.load(archive) as data:
        index = list(data["pairs"]).index("pec_near_minus")
        minus, plus = data["bare_u"][index]
        anchor_to_match = data["target_raw_wave"][index, 1, :3]
        bare_gap = float(np.abs(np.diff(data["target_raw_wave"][index, :, 3]))[0])
        hidden = float(data["hidden"][0])

    y_nom = 0.30 + 0.35j
    z0, f_hz, sigma = 50.0, 1e9, 2e-4
    ground = np.array([0, 0.55, 1.55])
    ze = z0 / y_nom

    def m(u, y):
        a, b, d = u[0, 0], u[0, 1], u[1, 1] + hidden
        return a + y - (b - y)**2 / (d + y)

    def wave(x, a, b, c, d):
        return (a * x + b) / (c * x + d)

    admittance = m(plus, 0) + ground
    raw = anchor_to_match
    left = np.column_stack((admittance, np.ones(3), -admittance * raw))
    coefficients = [*np.linalg.solve(left, raw), 1]
    checks = []
    for ron in (0.0, 5.0, 15.0, 30.0, 60.0):
        for coff in (0.0, 0.05, 0.10, 0.20):
            off = 0 if coff == 0 else z0 / (ze + 1 / (-1j * 2 * np.pi * f_hz * coff * 1e-12))
            on = z0 / (ze + ron)
            rho = np.array([m(u, on) - m(u, off) for u in (minus, plus)])
            off_plus = m(plus, off)
            predicted = wave(off_plus + rho, *coefficients)
            anchors = wave(off_plus + ground, *coefficients)
            weights = np.stack([
                np.prod([(predicted - anchors[k]) / (anchors[j] - anchors[k]) for k in range(3) if k != j], axis=0)
                for j in range(3)
            ])
            kappa = float(np.sqrt(1 + np.max(np.sum(np.abs(weights)**2, axis=0))))
            gap = float(np.abs(predicted[1] - predicted[0]))
            budget = (gap - 5 * sigma * kappa) / 2
            checks.append(dict(ron_ohm=ron, coff_pf=coff, raw_gap=gap, anchor_kappa=kappa,
                               gap_over_complex_rms=gap / (sigma * kappa),
                               residual_crosstalk_per_branch_budget=max(0.0, budget),
                               residual_isolation_db_lower_limit=float(-20 * np.log10(budget)) if budget > 0 else None))

    assert abs(checks[0]["raw_gap"] - bare_gap) < 1e-12
    return {"source_case": "pec_near_minus / pec_near_plus", "f_hz_illustrative": f_hz, "z0_ohm": z0,
            "raw_complex_noise_rms": sigma, "cases": checks}


def plot_topologies(path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.35), layout="constrained")
    left, right = axes
    stations = np.arange(3, 49)
    colors = ["#136768", "#69469b"]
    for q, color in zip((2, 3), colors):
        u1 = 1 / (1 + np.sqrt(2 * (stations - 1) / (q - 1)))
        u2 = 1 / (1 + np.sqrt(2) / (q - 1))

        def ladder_cut(u):
            return np.minimum(np.minimum(stations * u**2 / (q - 1),
                                         (1 - u)**2 / 2 + u**2 / (q - 1)), q * (1 - u)**2 / 2)

        left.plot(stations, np.maximum(ladder_cut(u1), ladder_cut(u2)), color=color, lw=2.4,
                  label=f"All local bridges, q = {q}")
    left.axhline(0.5, color="#233047", lw=2, label="Electrical-port cycle")
    for r, style in [(1, "--"), (2, ":")]:
        u = 1 / (1 + np.sqrt(2 * r))
        left.axhline(r * u**2, color="#b56929", ls=style, lw=2, label=f"q = 2, {r} mixed site" + ("s" if r > 1 else ""))
    left.set(xlabel="Antenna sites, m", ylabel=r"Minimum squared cut, $\lambda_*/b^2$",
             xlim=(3, 48), ylim=(0, 0.55), title="Fixed same-polarization rails")
    cap = np.linspace(0, 0.8, 161)
    right.plot(cap, np.minimum(0.5, 2 * cap**2), lw=2.5, color=colors[0], label="m long traces, closed")
    right.plot(cap, np.minimum(0.25, cap**2), lw=2.5, color=colors[1], label="m − 1 long traces, open")
    right.axvline(0.5, ls=":", color="#71828d", lw=1)
    right.set(xlabel=r"Long-trace conductance limit, $\ell/b$", ylabel=r"Optimum squared cut, $\lambda_*/b^2$",
              xlim=(0, 0.8), ylim=(0, 0.55), title="Long-trace budget, q = 2 or 3")
    for ax in axes:
        ax.grid(alpha=0.21)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=8.4)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=HERE / "evidence.json")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    result = {"graphs": validate_graphs(), "stabilizer": validate_stabilizer(), "scalar_rf_replay": replay_rf(args.archive)}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot_topologies(args.out.with_name("topology.png"))


if __name__ == "__main__":
    main()
