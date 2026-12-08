"""Replay detected physical bridge opens at 60 dB live raw-wave residual."""

import argparse
import csv
import importlib.util
from itertools import combinations, product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from engineering_cases import CASES, OUTPUT, ROOT, SIGMA, SOURCE, clean_impedances, reserve_workstation
from fault_cuts import periodic_graph, robust_dp


sys.path.insert(0, str(ROOT / ".artifacts/port_maxwell_20261203/w1_cal_baselines"))
from cal_core import extract, make_frame, right, sym  # noqa: E402

_layout_api = importlib.util.spec_from_file_location(
    "polarization_bridge_dp", ROOT / "research/port_maxwell_bridge_graph_20261207/verify.py"
)
_layout = importlib.util.module_from_spec(_layout_api)
_layout_api.loader.exec_module(_layout)

BRIDGE_BUDGET = .24
LONG_LIMIT = .08
ISOLATION_DB = 60.
LEAK_AMPLITUDE = 10 ** (-ISOLATION_DB / 20)
LAYOUTS = ("separate_polarizations", "single_ring", "two_open_tolerant")


def anchors(n):
    eye = np.eye(n)
    return np.stack((0 * eye, 1.5 * eye, 3. * eye, np.diag(np.geomspace(.35, 3.2, n))))


def obtain_unsigned_frame(loads, waves):
    """Use the existing five-state initializer's scale step before bridge parity."""
    w0 = waves[0]
    identity = np.eye(len(w0))
    dw = waves[1:] - w0
    a1, a2 = np.linalg.inv(dw[:2])
    p = sym(2 * loads[1, 0, 0] * (a1-a2))
    q = sym(2 * a2-a1)
    labeled = p @ right(dw[-1], identity-q @ dw[-1])
    values, modes = np.linalg.eig(labeled)
    rows, order = linear_sum_assignment(abs(np.diag(loads[-1])[:, None]-values))
    if not np.array_equal(rows, np.arange(len(w0))):
        raise ArithmeticError("standard labels did not give a complete permutation")
    modes = modes[:, order]
    gram = sym(right(np.linalg.solve(modes, p), modes.T))
    e = modes * np.sqrt(-2. * np.diag(gram).astype(complex))
    left = -2. * np.linalg.inv(e).T
    return make_frame(w0, left, q @ left, e), e


def physical_chart(background, rf, zref):
    """Convert the reciprocal Redheffer connection into the centered load chart."""
    direct, track, match = rf
    identity = np.eye(len(background))
    track_prime = right(track, identity+match)
    a = direct-track_prime @ track.T
    k = (2/zref)**.5 * track_prime
    q = np.linalg.inv(background) + right(identity-match, identity+match)/zref

    def observe(load):
        return sym(a+k @ np.linalg.solve(q+load, np.broadcast_to(k.T, load.shape)))

    def check_raw(z):
        s = 2 * np.linalg.inv(identity+zref*np.linalg.inv(z))-identity
        return direct + track @ np.linalg.solve(identity-s @ match, s) @ track.T

    np.testing.assert_allclose(observe(np.zeros_like(background)), check_raw(background), atol=3e-12, rtol=3e-12)
    return observe, np.sqrt(2)*np.linalg.solve(k.T, q), check_raw


def edges_for(n, layout):
    stations = n//2
    if layout == LAYOUTS[0]:
        edges = [(2*i+p, 2*((i+1) % stations)+p) for i in range(stations) for p in range(2)]
        h = min(BRIDGE_BUDGET/2, LONG_LIMIT)
    elif layout == LAYOUTS[1]:
        edges = [(i, (i+1) % n) for i in range(n)]
        h = min(BRIDGE_BUDGET/2, LONG_LIMIT)
    else:
        edges = periodic_graph(stations, 2, "path_diagonal")
        h = min(BRIDGE_BUDGET/4, LONG_LIMIT)
    return np.array(edges), h


def components(n, edges):
    neighbors = [[] for _ in range(n)]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    remaining = set(range(n))
    groups = []
    while remaining:
        origin = min(remaining)
        group, stack = [], [origin]
        remaining.remove(origin)
        while stack:
            i = stack.pop()
            group.append(i)
            for j in neighbors[i]:
                if j in remaining:
                    stack.append(j)
                    remaining.remove(j)
        groups.append(np.array(group))
    return groups


def read_noise(n, rng):
    i, j = np.triu_indices(n)
    values = (rng.standard_normal((6, len(i))) + 1j*rng.standard_normal((6, len(i)))) * (SIGMA/np.sqrt(2))
    noise = np.zeros((6, n, n), dtype=complex)
    noise[:, i, j] = noise[:, j, i] = values
    leak = np.zeros((n, n), dtype=complex)
    i, j = np.triu_indices(n, 1)
    leak[i, j] = leak[j, i] = LEAK_AMPLITUDE * np.exp(2j*np.pi*rng.random(len(i)))
    return noise, leak


def mincut_formula(layout, h, faults):
    degree = dict(zip(LAYOUTS, (0, 2, 4)))[layout]
    return max(degree-faults, 0)*h**2


def allowed_gauge_errors(estimate, truth, scale, groups):
    possible = [np.linalg.norm(estimate-truth)/scale]
    for flips in product((1, -1), repeat=len(groups)-1):
        if all(bits == 1 for bits in flips):
            continue
        direction = np.ones(len(estimate))
        for indices, multiplier in zip(groups[1:], flips, strict=True):
            direction[indices] = multiplier
        adjusted = estimate*(direction[:, None]*direction[None,:])
        possible.append(np.linalg.norm(adjusted-truth)/scale)
    return min(possible), max(possible)


def score_case(physics, case, ident, repetitions, output):
    start = perf_counter()
    zb, zt, rf, zref, sources = clean_impedances(physics, case)
    if any(np.max(abs(z-z.T)) > 5e-8 for z in (zb, zt)):
        raise ArithmeticError(f"{case}: archived impedances fail reciprocity")
    zb, zt = sym(zb), sym(zt)
    if any(np.min(np.linalg.eigvalsh((z+z.conj().T)/2)) <= 0 for z in (zb, zt)):
        raise ArithmeticError(f"{case}: archived impedances fail passivity")
    n = len(zb)
    eye = np.eye(n)
    tri = np.triu_indices(n)
    truth = np.linalg.inv(zt)-np.linalg.inv(zb)
    scale = np.linalg.norm(truth)
    observe, true_basis, true_wave = physical_chart(zb, rf, zref)
    clean_target = observe(truth)
    np.testing.assert_allclose(clean_target, true_wave(zt), atol=3e-12, rtol=3e-12)
    standard = anchors(n)
    clean_anchors = observe(standard)
    reference_frame, e0 = obtain_unsigned_frame(standard, clean_anchors)
    clean_sign = np.sign(np.einsum("kj,kj->j", e0.conj(), true_basis).real)
    signed = clean_sign[:, None]*clean_sign[None, :]
    np.testing.assert_allclose(signed*extract(reference_frame, clean_target), truth, atol=2e-9, rtol=2e-9)
    reports, saved_bridge, saved_anchor, saved_targets, saved_leak = [], [], [], [], []
    incidence = np.eye(n)
    clean_wave_sv = float(np.linalg.norm(clean_target, 2))
    if clean_wave_sv > 1 + 1e-10:
        raise ArithmeticError(f"{case}: clean raw wave is not passive")
    for rep in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence((20261208, ident, rep)))
        noise, leak = read_noise(n, rng)
        paid_anchors = clean_anchors+noise[:4]
        paid_target = clean_target+noise[5]
        frame, e = obtain_unsigned_frame(standard, paid_anchors)
        target_y = extract(frame, paid_target)
        true_sign = np.where(np.einsum("kj,kj->j", e.conj(), true_basis).real >= 0, 1, -1)
        signed = true_sign[:, None]*true_sign[None, :]
        oracle_error = np.linalg.norm(signed*target_y-truth)/scale
        basis_correlation = abs(np.einsum("kj,kj->j", e.conj(), true_basis))
        basis_correlation /= np.linalg.norm(e, axis=0)*np.linalg.norm(true_basis, axis=0)
        saved_anchor.append(paid_anchors[:, tri[0], tri[1]])
        saved_targets.append(paid_target[tri])
        saved_leak.append(leak[tri])
        for layout in LAYOUTS:
            edge_list, h = edges_for(n, layout)
            if h*np.bincount(edge_list.ravel(), minlength=n).max() > BRIDGE_BUDGET+1e-14:
                raise ArithmeticError("bridge budget violated")
            for count in range(3):
                cut = mincut_formula(layout, h, count)
                checked = robust_dp(n//2, 2, edge_list, np.full(len(edge_list), h**2), count)
                np.testing.assert_allclose(checked, cut, atol=1e-13, rtol=1e-13)
                for failed in combinations(range(len(edge_list)), count):
                    active = np.ones(len(edge_list), bool)
                    active[list(failed)] = False
                    edges = edge_list[active]
                    i, j = edges.T
                    node_groups = components(n, edges)
                    difference = incidence[i]-incidence[j]
                    y_bridge = .6*eye+h*difference.T @ difference
                    w_bridge = observe(y_bridge)+noise[4]+leak
                    transformed = extract(frame, w_bridge)
                    ob = transformed[i, j]
                    same, flipped = abs(ob+h)**2, abs(ob-h)**2
                    pairs = list(zip(i, j, same, flipped, strict=True))
                    cost, bits = _layout.solve_modules(n//2, 2, pairs, closed=True)
                    estimated_sign = 1-2*bits
                    ratio = estimated_sign*true_sign
                    within_group = all(np.all(ratio[g] == ratio[g[0]]) for g in node_groups)
                    correct = bool(np.all(ratio == ratio[0]))
                    estimate = target_y*(estimated_sign[:, None]*estimated_sign[None, :])
                    best, worst = allowed_gauge_errors(estimate, truth, scale, node_groups)
                    bare_admittance = np.linalg.inv(zb)+estimate
                    predicted_s = 2*np.linalg.inv(eye+zref*bare_admittance)-eye
                    reports.append({
                        "physics": physics, "material_id": case, "frequency_f0": 1.,
                        "ports": n, "layout": layout, "open_bridges": count,
                        "fault_edges": ";".join(f"{edge_list[f,0]}-{edge_list[f,1]}" for f in failed),
                        "replicate": rep, "isolation_db": ISOLATION_DB,
                        "raw_sigma": SIGMA, "standard_states": 5, "target_states": 1,
                        "intact_edges": len(edges), "mincut_w2_worst": cut,
                        "component_count": len(node_groups), "unique_and_correct": bool(within_group and len(node_groups)==1),
                        "discrete_gauge_choices": 2 ** (len(node_groups)-1),
                        "all_signs_correct_tie_included": correct,
                        "componentwise_signs_correct": bool(within_group),
                        "sign_fit_cost": float(cost), "truth_gauge_relative_error": float(oracle_error),
                        "delta_admittance_rel_l2": float(np.linalg.norm(estimate-truth)/scale),
                        "best_admissible_gauge_delta_admittance_rel_l2": float(best),
                        "worst_admissible_gauge_delta_admittance_rel_l2": float(worst),
                        "min_labeled_basis_correlation": float(np.min(basis_correlation)),
                        "estimated_intrinsic_target_sigma_max": float(np.linalg.norm(predicted_s, 2)),
                        "clean_raw_target_sigma_max": clean_wave_sv,
                    })
                    saved_bridge.append(w_bridge[tri])
    destination = output / f"bridge_raw_{case}.npz"
    np.savez_compressed(destination, raw_bridge=np.stack(saved_bridge), raw_anchors=np.stack(saved_anchor),
                        raw_off_target=np.stack(saved_targets), raw_bridge_leakage=np.stack(saved_leak),
                        clean_anchors=clean_anchors, clean_off_target=clean_target, delta_reference=truth,
                        background_impedance=zb, raw_ij=np.stack(tri), anchors=standard)
    for index, row in enumerate(reports):
        row["bridge_raw_array"] = destination.name
        row["bridge_raw_row"] = index
    raw_path = destination.resolve()
    if raw_path.is_relative_to(ROOT):
        raw_path = raw_path.relative_to(ROOT)
    info = {"physics": physics, "source": [str(Path(p).relative_to(ROOT)) for p in sources],
            "runtime_wall_seconds": perf_counter()-start, "raw_waves": str(raw_path)}
    return reports, info


def summarize(rows):
    table = []
    for physics in CASES:
        for layout in LAYOUTS:
            for count in range(3):
                subset = [r for r in rows if (r["physics"],r["layout"],r["open_bridges"]) == (physics,layout,count)]
                if not subset:
                    continue
                materials = sorted({r["material_id"] for r in subset})
                per_case = [[r for r in subset if r["material_id"] == x] for x in materials]
                success = [np.mean([r["unique_and_correct"] for r in rr]) for rr in per_case]
                component_success = [np.mean([r["componentwise_signs_correct"] for r in rr]) for rr in per_case]
                errors = [np.median([r["delta_admittance_rel_l2"] for r in rr]) for rr in per_case]
                worst_gauge = [max(r["worst_admissible_gauge_delta_admittance_rel_l2"] for r in rr) for rr in per_case]
                table.append({
                    "physics": physics, "ports": subset[0]["ports"], "layout": layout, "open_bridges": count,
                    "mother_materials": len(materials), "cases_with_all_signs_unique_and_correct_for_every_fault": int(np.sum(np.array(success)==1)),
                    "paired_settings": len(subset), "mean_unique_correct_rate": float(np.mean(success)),
                    "mean_component_correct_rate": float(np.mean(component_success)),
                    "mincut_w2_worst": max(r["mincut_w2_worst"] for r in subset),
                    "median_materialwise_delta_admittance_rel_l2": float(np.median(errors)),
                    "max_delta_admittance_rel_l2": max(r["delta_admittance_rel_l2"] for r in subset),
                    "median_materialwise_worst_fault_and_gauge_rel_l2": float(np.median(worst_gauge)),
                    "max_fault_and_gauge_rel_l2": max(worst_gauge),
                    "max_target_sigma_max": max(r["estimated_intrinsic_target_sigma_max"] for r in subset),
                })
    return table


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("at least one paired raw-noise draw is needed")
    reserve_workstation()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, info = [], {}
    for physics, cases in CASES.items():
        for case in cases:
            result, item = score_case(physics, case, len(info), args.repetitions, args.output)
            rows.extend(result)
            info[case] = item
            print(f"{physics}: {case} {len(result)} fault settings in {item['runtime_wall_seconds']:.2f}s", flush=True)
    aggregate = summarize(rows)
    write_csv(args.output/"bridge_fault_trials.csv", rows)
    write_csv(args.output/"bridge_summary.csv", aggregate)
    (args.output/"bridge_contract.json").write_text(json.dumps({
        "budget": BRIDGE_BUDGET, "long_bridge_cap": LONG_LIMIT, "switch_residual_amplitude": LEAK_AMPLITUDE,
        "raw_sigma": SIGMA, "noise_replicates_per_material": args.repetitions, "sources_and_time": info,
        "summary": aggregate,
    }, indent=2)+"\n")


if __name__ == "__main__":
    main()
