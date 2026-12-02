"""Offline selected-endpoint replay with a fitted P3 FEM and denser BIE.

This program requires a sealed selected candidate and its algorithm ledger. No
optimizer is invoked. The P3 path consumes an independently sampled polygon,
uses the original candidate material at each connected region, and reads
receivers through volume quadrature. It does not use production operators.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import root
from shapely.geometry import Polygon
from shapely.validation import explain_validity
from threadpoolctl import threadpool_limits

from bie import Boundary, Ports, solve_state
from fitted_reference import solve_fitted


POLS = ("tm", "te")


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def rel(x, y):
    denom = max(float(np.linalg.norm(y)), np.finfo(float).tiny)
    return float(np.linalg.norm(x-y)/denom)


def sampled_spline(points, max_chord, max_sag):
    """Polygonize the periodic interpolant while controlling chord and sag."""
    p = np.asarray(points, dtype=float)
    count = len(p)
    spline = CubicSpline(np.arange(count+1), np.vstack((p, p[0])), bc_type="periodic")
    lower, upper = np.arange(count, dtype=float), np.arange(1, count+1, dtype=float)
    for _ in range(12):
        left = spline(lower)
        right = spline(upper)
        chord = right-left
        length = np.linalg.norm(chord, axis=1)
        frac = np.array([.25, .5, .75])
        curve = spline(lower[:, None] + (upper-lower)[:, None]*frac)
        linear = left[:, None] + chord[:, None]*frac[:, None]
        sag = np.linalg.norm(curve-linear, axis=-1).max(axis=1)
        split = (length > max_chord) | (sag > max_sag)
        if not split.any():
            return left, spline, float(sag.max())
        midpoint = (lower[split]+upper[split])/2
        lower = np.sort(np.r_[lower, midpoint])
        upper = np.sort(np.r_[upper, midpoint])
    raise ValueError("Spline polygonization refinement did not reach its tolerance")


def fitted_geometry(curves, parent, epsilon, wave, mesh_level):
    if mesh_level == "fine":
        chord, sag = wave/22, wave*.000065
    else:
        chord, sag = wave/17, wave*.00018
    samples = [sampled_spline(p, chord, sag) for p in curves]
    polygons = [Polygon(points) for points, _, _ in samples]
    if any(not p.is_valid or p.is_empty for p in polygons):
        raise ValueError("A selected spline is invalid under the independent dense replay")
    for j, k in combinations(range(len(curves)), 2):
        pa, pb = polygons[j], polygons[k]
        if pa.boundary.intersects(pb.boundary):
            raise ValueError(f"Replay spline boundaries {j} and {k} intersect")
    for j, polygon in enumerate(polygons):
        containers = [(p.area, k+1) for k, p in enumerate(polygons)
                      if k != j and p.contains(polygon)]
        owner = min(containers)[1] if containers else 0
        if owner != parent[j]:
            raise ValueError("Dense Spline replay does not preserve sealed region ownership")
    loops = []
    for j, (points, _, _) in enumerate(samples, 1):
        holes = [samples[k][0] for k in np.flatnonzero(parent == j)]
        material = Polygon(points, holes)
        seed = material.representative_point()
        if not material.is_valid or not material.contains(seed):
            raise ValueError("A selected region has no valid interior triangle seed")
        loops.append(dict(points=points.tolist(), epsilon=float(epsilon[j]),
                          seed=list(seed.coords[0])))
    return dict(loops=loops), dict(max_sag=max((s for _, _, s in samples), default=0.),
                                   segments=[len(p) for p, _, _ in samples])


def dense_admissibility(curves):
    rows = []
    for j, points in enumerate(curves, 1):
        n = len(points)
        spline = CubicSpline(np.arange(n+1), np.vstack((points, points[0])), bc_type="periodic")
        trials = {}
        for factor in (6, 12, 16, 32, 64, 128, 256):
            t = np.linspace(0, n, factor*n, endpoint=False)
            curve = spline(t)
            polygon = Polygon(curve)
            trials[factor] = dict(valid=bool(polygon.is_valid),
                                  diagnostic=explain_validity(polygon), area=float(polygon.area))
        item = dict(loop=j, control_points=n, sampled=trials)
        diagnosis = trials[256]["diagnostic"]
        if diagnosis.startswith("Self-intersection["):
            crossing = np.fromstring(diagnosis.split("[", 1)[1].rstrip("]"), sep=" ")
            distance = np.linalg.norm(curve-crossing, axis=1)
            candidates = np.flatnonzero((distance <= np.roll(distance, 1))
                                        & (distance <= np.roll(distance, -1)))
            nearest = candidates[np.argsort(distance[candidates])[:2]]
            if len(nearest) == 2:
                result = root(lambda q: spline(q[0])-spline(q[1]), t[nearest],
                              jac=lambda q: np.column_stack((spline(q[0], 1), -spline(q[1], 1))),
                              tol=1e-11)
                gap = np.linalg.norm(result.fun)
                separation = min(abs(result.x[0]-result.x[1]), n-abs(result.x[0]-result.x[1]))
                if gap <= 1e-10 and separation > 1e-5:
                    item["spline_intersection"] = dict(parameters=result.x.tolist(),
                        position=spline(result.x[0]).tolist(), separation=float(separation),
                        solved_gap=float(gap), velocity_det=float(np.linalg.det(
                            np.column_stack((spline(result.x[0], 1), spline(result.x[1], 1))))))
        rows.append(item)
    return rows


def match_coordinates(sub, all_values):
    size = np.linalg.norm(sub[:, None] - all_values[None, :], axis=2)
    selected = np.argmin(size, axis=1)
    if len(np.unique(selected)) != len(sub) or np.max(size[np.arange(len(sub)), selected]) > 1e-10:
        raise ValueError("Online port coordinates do not map uniquely into the audit array")
    return selected


def truth_metrics(prediction, truth, double, fit):
    return dict(all=rel(prediction, truth), fit=rel(prediction[fit], truth[fit]),
                double_hold=rel(prediction[double], truth[double]) if double.any() else None)


def verify_ledger(selected, trace, candidate, online, recomputed):
    outcomes = [event for event in trace["events"] if event["kind"] == "physical_audit"]
    eligible = [event for event in outcomes if event["eligible"]]
    best = min(eligible, key=lambda event: (event["objective"], event["serial"]))
    selected_audit = int(selected["selected_audit"])
    winning_time = float(best["audit_completed_wall_s"])
    trace_verified = (selected_audit == best["serial"] == trace["selected_audit"]
                      and bool(selected["eligible"])
                      and abs(winning_time-float(selected["audit_wall_s"])) <= 1e-12
                      and winning_time <= trace["wall_budget_s"]
                      and all(event["audit_completed_wall_s"] <= trace["wall_budget_s"]
                              for event in eligible)
                      and all(event["audit_completed_wall_s"] > trace["wall_budget_s"]
                              for event in outcomes if not event["eligible"]))
    identical_candidate = all(
        key in candidate and np.array_equal(selected[key], candidate[key])
        for key in ("points", "offsets", "epsilon", "parent", "panels",
                    "train_prediction_tm", "train_prediction_te"))
    port_difference = {}
    whitened_square = 0.0
    energy = 0.0
    for pol in POLS:
        pred = recomputed[pol]
        measured = online[f"train_{pol}"]
        keep = online.get(f"mask_{pol}", np.ones(pred.shape, dtype=bool))
        sigma = float(online[f"sigma_{pol}"])
        r = (pred-measured)[keep]/sigma
        whitened_square += np.vdot(r, r).real
        whitened_data = measured[keep]/sigma
        energy += np.vdot(whitened_data, whitened_data).real
        port_difference[pol] = rel(pred, selected[f"train_prediction_{pol}"])
    normalized = "whitened_squared" in selected
    objective = (0.5*whitened_square/max(energy, np.finfo(float).tiny)
                 if normalized else whitened_square)
    rel_objective = abs(float(selected["objective"])-objective)/max(1., abs(objective))
    return dict(selected_audit=selected_audit, fit_algebra_residual=best["algebra_relative_residual"],
                eligible_physical_audits=len(eligible), audit_seconds=winning_time,
                wall_budget_s=trace["wall_budget_s"], trace_verified=trace_verified,
                selected_matches_archived_candidate=identical_candidate,
                same_quadrature_train_relative=port_difference,
                recomputed_whitened_squared=float(whitened_square),
                whitened_data_energy=float(energy),
                objective_normalized_half_square=normalized,
                optimizer_objective_recomputed=float(objective),
                objective_normalized_absolute_difference=float(rel_objective))


def extrapolated_traces(state, curves, parent, wave):
    """Two one-sided distances extrapolated to the selected smooth boundary."""
    total_squares = np.zeros(4)
    sample_count = 0
    for j, p in enumerate(curves, 1):
        n = len(p)
        q = np.linspace(0, n, max(16, 2*n), endpoint=False) + .0623
        spline = CubicSpline(np.arange(n+1), np.vstack((p, p[0])), bc_type="periodic")
        x = spline(q)
        tangent = spline(q, 1)
        normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        normal *= np.sign(Polygon(p).exterior.is_ccw-.5)
        side = []
        for sign, region in ((-1, j), (1, int(parent[j-1]))):
            first, second = [], []
            for distance in (4e-4*wave, 2e-4*wave):
                field, grad = state.field(x + sign*distance*normal, regions=region)
                first.append(field)
                second.append(np.einsum("nsi,ni->ns", grad, normal)/state.medium.a[region])
            side.append((2*first[1]-first[0], 2*second[1]-second[0]))
        zl, ql = side[0]
        zr, qr = side[1]
        total_squares += [np.linalg.norm(zl-zr)**2, np.linalg.norm(ql-qr)**2,
                          (np.linalg.norm(zl)**2+np.linalg.norm(zr)**2)/2,
                          (np.linalg.norm(ql)**2+np.linalg.norm(qr)**2)/2]
        sample_count += len(x)
    if not sample_count:
        return dict(control_checks=0, scalar_jump=0., flux_jump=0.)
    normalized = np.sqrt(total_squares[:2]/np.maximum(total_squares[2:], 1e-30))
    return dict(control_checks=sample_count, scalar_jump=float(normalized[0]),
                flux_jump=float(normalized[1]),
                offsets_waves=[.0004, .0002])


def audit_case(case, outputs):
    name = str(case["id"])
    path = Path(case["selected"])
    selected = read_npz(path)
    trace = json.loads((path.parent/"trace.json").read_text())
    source = path.parent/"candidates"/f'{int(selected["selected_audit"]):04d}.npz'
    archived = read_npz(source)
    online = read_npz(case["online"])
    all_data = read_npz(case.get("all_ports", case["online"]))
    pols = [p for p in POLS if f"train_{p}" in online]
    if pols != list(POLS) or str(online.get("source_kind", "plane")) != "plane":
        raise ValueError("This independent P3 receipt is for paired plane-wave cases")
    k = float(selected["k0"])
    dirs, rx = all_data["incident_directions"], all_data["receiver_points"]
    fit_s = match_coordinates(online["incident_directions"], dirs)
    fit_r = match_coordinates(online["receiver_points"], rx)
    fit = np.ix_(fit_s, fit_r)
    double = all_data.get("double_hold", np.zeros((len(dirs), len(rx)), dtype=bool))
    if double.shape != (len(dirs), len(rx)):
        raise ValueError("Double holdout mask does not match port axes")
    rad = rx/np.linalg.norm(rx, axis=1, keepdims=True)
    antenna = np.column_stack((-rad[:, 1], rad[:, 0]))
    if "receiver_directions" in online and not np.allclose(
            online["receiver_directions"], rad[fit_r], atol=1e-12):
        raise ValueError("Independent P3 depends on the frozen radial-view electric antenna")
    q = selected["points"]
    curves = [q[a:b] for a, b in zip(selected["offsets"][:-1], selected["offsets"][1:])]
    epsilon, parent, panels = [selected[key] for key in ("epsilon", "parent", "panels")]
    wave = 2*np.pi/k
    geometries, samples, fitted, bie_native, bie_refined, trace_jumps = {}, {}, {}, {}, {}, {}
    admissibility = dense_admissibility(curves)
    geometry_failure = None
    if curves:
        try:
            for mesh_level in ("coarse", "fine"):
                geometries[mesh_level], samples[mesh_level] = fitted_geometry(
                    curves, parent, epsilon, wave, mesh_level)
        except ValueError as error:
            geometry_failure = str(error)
        if any(not trial["sampled"][256]["valid"] for trial in admissibility):
            geometry_failure = "Independent 256-point-per-interval audit finds an invalid spline"
    native_res = {}
    start, cpu_start = perf_counter(), process_time()
    for pol in POLS:
        ports = Ports(dirs, rx, pol.upper(), receiver_directions=antenna)
        b = [Boundary(q, j+1, int(parent[j]), panels=int(n))
             for j, (q, n) in enumerate(zip(curves, panels))]
        state = solve_state(b, epsilon, k, ports, order=4)
        bie_native[pol] = state.prediction
        native_res[pol] = state.relative_residual
        del state
        if geometry_failure:
            continue
        state = solve_state(b, epsilon, k, ports, order=5)
        bie_refined[pol] = state.prediction
        trace_jumps[pol] = extrapolated_traces(state, curves, parent, wave)
        del state
    ledger = verify_ledger(selected, trace, archived, online,
                           {p: pred[fit] for p, pred in bie_native.items()})
    arrays = {"incident_directions": dirs, "receiver_points": rx, "receiver_vectors": antenna,
              "train_tx": fit_s, "train_rx": fit_r, "double_hold": double,
              "points": q, "offsets": selected["offsets"], "epsilon": epsilon,
              "parent": parent, "panels": panels}
    payload = dict(id=name, selected=str(path), trace_eligibility=ledger,
                   native_residual=native_res, topology_parent=parent.tolist(),
                   spline_admissibility=admissibility)
    if geometry_failure:
        arrays.update({f"{p}_native_algebraic": d for p, d in bie_native.items()})
        payload.update(status="invalid_selected_geometry", reason=geometry_failure,
                       wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu_start)
        np.savez_compressed(outputs/f"{name}_replay.npz", **arrays)
        (outputs/f"{name}_replay.json").write_text(json.dumps(payload, indent=2)+"\n")
        return payload
    if curves:
        for mesh_level, ppw in (("coarse", 8.), ("fine", 10.)):
            geometry = geometries[mesh_level]
            fitted[mesh_level], receipt = solve_fitted(geometry, k, dirs, rx, elements_per_wave=ppw)
            samples[mesh_level].update(receipt)
    else:
        fitted = {level: {p: np.zeros((len(dirs), len(rx)), dtype=complex)
                          for p in POLS} for level in ("coarse", "fine")}
        geometries = {level: {"loops": []} for level in fitted}
        samples = {level: dict(exact_vacuum=True, segments=[]) for level in fitted}
    metrics = {}
    for pol in POLS:
        fine, coarse = (fitted[level][pol] for level in ("fine", "coarse"))
        native, corrected = bie_native[pol], bie_refined[pol]
        values = dict(native_bie=native, refined_bie=corrected, fitted_p3_coarse=coarse,
                      fitted_p3_fine=fine)
        if f"truth_{pol}" in all_data:
            values["truth"] = all_data[f"truth_{pol}"]
        arrays.update({f"{pol}_{origin}": value for origin, value in values.items()})
        metrics[pol] = dict(
            fitted_refinement=truth_metrics(coarse, fine, double, fit),
            bie_refinement=truth_metrics(native, corrected, double, fit),
            independent_minus_native=truth_metrics(native, fine, double, fit),
            independent_minus_refined=truth_metrics(corrected, fine, double, fit),
            prediction_error={name: truth_metrics(data, values["truth"], double, fit)
                              for name, data in values.items() if name != "truth"}
            if "truth" in values else None)
    payload.update(status="replayed", metrics=metrics, p3=samples,
                   extrapolated_continuity=trace_jumps,
                   wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu_start)
    np.savez_compressed(outputs/f"{name}_replay.npz", **arrays)
    (outputs/f"{name}_mesh_geometry.json").write_text(json.dumps(geometries)+"\n")
    (outputs/f"{name}_replay.json").write_text(json.dumps(payload, indent=2)+"\n")
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path,
                   help="JSON list of id, selected, online, and optional all_ports")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.manifest.read_text())
    results = []
    with threadpool_limits(limits=1, user_api="blas"):
        for case in cases:
            print(f"Independent forward replay {case['id']}", flush=True)
            result = audit_case(case, args.out)
            results.append(result)
            print(json.dumps({"id": result["id"], "seconds": result["wall_seconds"],
                              "status": result["status"],
                              "result": result.get("metrics", result.get("reason"))}), flush=True)
    (args.out/"bie_endpoint_replay.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
