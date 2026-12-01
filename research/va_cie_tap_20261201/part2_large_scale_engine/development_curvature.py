"""Measure the second-order scattering term in a common two-direction subproblem."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

import assets
from cpu_reference import score_material
from inverse_physics import BandModel
from large_data import _atomic_json, _atomic_npz, coords
from multiband_data import load_offline, load_online
from score_part2 import ScoreOptions, evaluate_holdout


RADII = (.25, .75)
BACKTRACK = (1., .5, .25)


def data_hessians(directions, green_tangents, jt, adjoint, normalization):
    """Two-dimensional Gauss–Newton and exact residual-weighted data Hessian."""
    size = directions.shape[1]
    gn = directions.new_zeros((size, size))
    correction = torch.zeros_like(gn)
    for i in range(size):
        for j in range(i, size):
            gn[i, j] = gn[j, i] = (jt[i].conj()*jt[j]).real.sum()/normalization
            two_scattering = (directions[:, i, None]*green_tangents[j] +
                              directions[:, j, None]*green_tangents[i])
            correction[i, j] = correction[j, i] = (adjoint.conj()*two_scattering).real.sum()
    return gn, correction


def prior_hessian(reg, material, directions):
    """Second derivative of the frozen anisotropic smoothed-TV objective."""
    values = material.reshape(reg.shape)
    probes = directions.T.reshape((directions.shape[1],) + reg.shape)
    result = directions.new_zeros((directions.shape[1], directions.shape[1]))
    for axis in (0, 1):
        base = torch.diff(values, dim=axis)*reg.edge_scale
        variations = (torch.diff(probes, dim=axis+1)*reg.edge_scale).flatten(1)
        weight = 2*reg.smooth + reg.tv*reg.epsilon**2/(base.square()+reg.epsilon**2).pow(1.5)
        result += (variations*weight.ravel()) @ variations.T
    return result/max(1, reg.edges)


def _clip(polygon, normal, bound):
    tol = 4e-13
    points = []
    for a, b in zip(polygon[-1:]+polygon[:-1], polygon):
        sa, sb = float(normal@a-bound), float(normal@b-bound)
        if (sa <= tol) != (sb <= tol):
            fraction = np.clip(sa/(sa-sb), 0., 1.)
            points.append(a+fraction*(b-a))
        if sb <= tol:
            points.append(b)
    return points


def feasible_polygon(directions, material, upper, radius):
    max_coefficient = radius*np.sqrt(len(material))
    polygon = [max_coefficient*np.asarray(p) for p in ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))]
    available_up = np.minimum(radius, upper-material)
    available_down = np.minimum(radius, material)
    for norm, lo, hi in zip(directions, available_down, available_up):
        if np.linalg.norm(norm) <= 1e-14:
            continue
        polygon = _clip(polygon, norm, hi)
        polygon = _clip(polygon, -norm, lo)
        if not polygon:
            raise ArithmeticError("The contrast box must contain the original point")
    return polygon, available_down, available_up


def _minimize(gradient, hessian, polygon, directions, down, up):
    def model(x):
        return float(gradient@x+.5*x@hessian@x)

    points = [np.zeros(2), *polygon]
    for a, b in zip(polygon, polygon[1:]+polygon[:1]):
        vector = b-a
        quadratic = float(vector@hessian@vector)
        if quadratic > 0:
            t = -float(vector@(gradient+hessian@a))/quadratic
            if 0 < t < 1:
                points.append(a+t*vector)
    try:
        interior = np.linalg.solve(hessian, -gradient)
    except np.linalg.LinAlgError:
        interior = None
    if interior is not None:
        displacement = directions@interior
        if np.all(displacement >= -down-1e-11) and np.all(displacement <= up+1e-11):
            points.append(interior)
    return min(points, key=model)


def original_model(model, current, *, seconds):
    begin, cpu = perf_counter(), process_time()
    deadline = begin+seconds
    material = current.material
    E = model.b+model.green.apply(current.current)
    rhs = model.ports.adjoint(current.prediction-model.ports.Y)/model.ports.y2
    adjoint = model.solve(current.engine, rhs, deadline, kind="curvature_residual_adjoint", adjoint=True)
    if adjoint is None:
        raise RuntimeError("Residual adjoint failed the original equation")
    gDATA = (adjoint.conj()*E).real.sum(1)
    _, gREG = model.reg.value_grad(material)
    g = gDATA+gREG
    free = model.roi & ~((material <= 0) & (g > 0) | (material >= model.upper) & (g < 0))
    g = torch.where(free, g, 0.)
    diag = (E.abs().square()*model.receiver_energy).sum(1)/model.ports.y2
    damping = .05*diag.clamp_min(diag[model.roi].mean()*.05)+model.reg.curvature_bound
    inverse = (diag+damping).clamp_min(1e-30).reciprocal()
    raw1 = -inverse*g
    d1 = raw1/raw1.norm()

    def calculate(d, i):
        field = model.solve(current.engine, E*d[:, None], deadline, kind=f"curvature_tangent_{i}")
        if field is None:
            raise RuntimeError(f"Tangent {i} failed the original equation")
        return field, model.ports.apply(field)

    U1, JU1 = calculate(d1, 1)
    normal = model.adjoint(current, E, JU1, deadline)
    if normal is None:
        raise RuntimeError("The first normal product adjoint failed")
    hd = torch.where(free, normal+damping*d1, 0.)
    length = float(torch.dot(g*inverse, g)/torch.dot(d1, hd).clamp_min(1e-30))
    residual = -g - length/raw1.norm()*hd
    raw2 = inverse*residual
    # The first raw PCG direction already spans its conjugate component.
    perpendicular = raw2 - torch.dot(d1, raw2)*d1
    d2 = perpendicular/perpendicular.norm()
    U2, JU2 = calculate(d2, 2)
    directions = torch.stack((d1, d2), dim=1)
    tangents = (U1, U2)
    start_curvature = perf_counter()
    g_tangent = tuple(model.green.apply(t) for t in tangents)
    gn, curvature = data_hessians(directions, g_tangent, (JU1, JU2), adjoint, model.ports.y2)
    prior = prior_hessian(model.reg, material, directions)
    setup = dict(wall_seconds=perf_counter()-begin, cpu_seconds=process_time()-cpu,
                 explicit_second_scattering_wall_seconds=perf_counter()-start_curvature,
                 physical_gradient_projection=(directions.T@g).cpu().tolist(),
                 gauss_newton=gn.cpu().tolist(), prior_hessian=prior.cpu().tolist(),
                 residual_weighted_curvature=curvature.cpu().tolist(), receipt=list(model.receipts))
    return directions, directions.T@g, gn+prior, curvature, setup


@torch.no_grad()
def run(data, source, output, device, seconds):
    prior_path = source.with_suffix(".json")
    run_record = json.loads(prior_path.read_text(encoding="utf-8"))
    case, side, frequency = run_record["observation"], run_record["side"], run_record["scale"]
    if not case.startswith("part2_dev_") or run_record["method"] != "dbim":
        raise ValueError("Use sealed DBIM endpoints from the two registered development objects")
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as archive:
        m = archive[f"f{frequency}_material"]
    scan = load_online(data, case, side, frequencies=(frequency,))
    setup_begin = perf_counter()
    backend = "cudss" if device.type == "cuda" else "scipy"
    parameters = dict(run_record["settings"], backend=backend, audit_rtol=1e-10)
    model = BandModel(scan.high, (side, side), (coords(side)**2).sum(1) <= .25,
                      device, parameters, setup_begin)
    incumbent = model.audit(torch.as_tensor(m, device=device), setup_begin+seconds,
                            stage="sealed_dbim_endpoint", select=False)
    if incumbent is None:
        raise RuntimeError("Cannot reproduce the sealed original endpoint")
    dirs, grad, gn, correction, theory = original_model(model, incumbent, seconds=seconds)
    direction_np = dirs.cpu().numpy()
    gradient = grad.cpu().numpy()
    current_score = incumbent.row["phi"]
    solutions, rows = dict(initial=m), []
    choices = {}
    for label, hessian in (("gn", gn), ("second_scattering", gn+correction)):
        matrix = hessian.cpu().numpy()
        begins, cpu = perf_counter(), process_time()
        deadline = begins+seconds
        trials = []
        chosen = None
        for radius in RADII:
            polygon, below, above = feasible_polygon(direction_np, m, model.upper.cpu().numpy(), radius)
            theta = _minimize(gradient, matrix, polygon, direction_np, below, above)
            delta = dirs@torch.as_tensor(theta, device=device)
            for factor in BACKTRACK:
                trial0 = len(model.receipts)
                trial = model.audit(incumbent.material+factor*delta, deadline,
                                    stage=f"{label}_{radius:g}_{factor:g}", initial=incumbent.current,
                                    select=False)
                row = dict(radius=radius, fraction=factor, theta=theta.tolist(), polygon_vertices=len(polygon),
                           delta_inf=float(delta.abs().amax())*factor, paid_original_receipts=model.receipts[trial0:])
                if trial is not None:
                    row.update(phi=trial.row["phi"], train=trial.row["train_residual"])
                    if row["phi"] < current_score and (chosen is None or row["phi"] < chosen.row["phi"]):
                        chosen = trial
                        choices[label] = factor*theta
                    trial.close()
                trials.append(row)
        report = dict(method=label, eigenvalues=np.linalg.eigvalsh(matrix).tolist(), trials=trials,
                      outcome="kept_endpoint" if chosen is None else "decreased_original_objective",
                      phi=current_score if chosen is None else chosen.row["phi"],
                      wall_seconds=perf_counter()-begins, cpu_seconds=process_time()-cpu)
        rows.append(report)
        solutions[label] = m if chosen is None else chosen.material.cpu().numpy()
    incumbent.close()
    angle = None
    if len(choices) == 2:
        a, b = choices["gn"], choices["second_scattering"]
        angle = float(np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)), -1, 1))))
    _atomic_npz(output.with_suffix(".npz"), **solutions, directions=direction_np)
    _atomic_json(output.with_suffix(".json"), dict(case=case, side=side, frequency=frequency,
                 starts_from_dbim_phi=current_score, theory=theory, records=rows, direction_angle_degrees=angle))
    truth = load_offline(data, case, side)
    scores = {}
    for label, material in solutions.items():
        fields = {}
        score = score_material(material, truth.material)
        options = ScoreOptions(data, source.parent, output.parent, str(device), backend, False, 240, 48)
        prediction, blind = evaluate_holdout(material, side, truth.high, options)
        scores[label] = dict(score, blind=blind)
        if prediction is not None:
            fields["heldout_"+label] = prediction
        _atomic_npz(output.parent/(output.name+"_"+label+"_blind.npz"), **fields)
    _atomic_json(output.parent/(output.name+"_score.json"), scores)
    print(case, angle, {name: (r["rel_l2"], r["iou"]) for name, r in scores.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seconds", type=float, default=100)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.source, args.out, torch.device(args.device), args.seconds)
