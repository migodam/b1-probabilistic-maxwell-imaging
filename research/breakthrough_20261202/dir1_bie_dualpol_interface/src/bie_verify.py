"""Offline analytic mode, field, and derivative validation for the BIE."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bie import Boundary, Ports, solve_state, value, value_jac, value_vjp
from bie_analytic import layer_field, layer_ports


K = 2*np.pi


def ring(count, shift=0.0):
    phi = np.arange(count)*2*np.pi/count + shift
    return np.column_stack((np.cos(phi), np.sin(phi)))


def tangent(vector):
    return np.column_stack((-vector[:, 1], vector[:, 0]))


def relative(x, y):
    return float(np.linalg.norm(x-y)/np.linalg.norm(y))


def layered_boundaries(radii, epsilon, center, controls, reverse=False):
    boundary = []
    air_first = epsilon[::-1]
    unit = ring(controls)
    for i, r in enumerate(radii[::-1]):
        points = center+r*unit
        if reverse:
            points = points[np.r_[0, np.arange(controls-1, 0, -1)]]
        boundary.append(Boundary(points, i+1, i))
    return boundary, air_first


def audit_layer(test, out, arrays):
    name, center, radii, epsilon, controls, kind = test
    tx, rx = ring(12, .17), 3.1*ring(24, .37)
    gain = None
    if kind == "point":
        tx *= 2.5
        gain = np.linspace(.8, 1.2, len(tx))*np.exp(1j*np.linspace(-.4, .5, len(tx)))
    points = np.concatenate([center + (r+h)*ring(35, .075)
                             for r in radii for h in (-.012, .012)])
    for pol in ("TM", "TE"):
        vector = tangent(rx)/3.1
        ports = Ports(tx, rx, pol, source_kind=kind, receiver_directions=vector,
                      source_gains=gain)
        far = replace(ports, receiver_points=rx/3.1, receiver_kind="far")
        exact = layer_ports(pol, K, radii, epsilon, center, tx, rx, vector,
                            kind, gain, max_mode=46)
        exact_far = layer_ports(pol, K, radii, epsilon, center, tx, rx/3.1, vector,
                                kind, gain, far=True, max_mode=46)
        exact_field, exact_grad = layer_field(pol, K, radii, epsilon, center,
                                               tx, points, kind, gain, max_mode=46)
        for n in controls:
            boundaries, eps = layered_boundaries(radii, epsilon, center, n)
            start = perf_counter()
            state = solve_state(boundaries, eps, K, ports, 4)
            signal = state.prediction
            wall = perf_counter()-start
            row = dict(test=name, polarization=pol, controls_per_boundary=n,
                       collocation=state.n, finite=relative(signal, exact), seconds=wall,
                       residual=state.residual)
            if n == controls[-1]:
                reversed_loops, _ = layered_boundaries(radii, epsilon, center, n,
                                                       reverse=True)
                row["orientation_reverse"] = relative(
                    value(reversed_loops[::-1], eps, K, ports), signal)
                row["far"] = relative(value(boundaries, eps, K, far), exact_far)
                field, grad = state.field(points)
                row["one_sided_scalar"] = relative(field, exact_field)
                row["one_sided_gradient"] = relative(grad, exact_grad)
                arrays[f"{name}_{pol}_prediction"] = signal
                arrays[f"{name}_{pol}_exact"] = exact
                arrays[f"{name}_{pol}_field"] = field
                arrays[f"{name}_{pol}_field_exact"] = exact_field
                arrays[f"{name}_{pol}_gradient"] = grad
                arrays[f"{name}_{pol}_gradient_exact"] = exact_grad
                arrays[f"{name}_{pol}_points"] = points
            out.append(row)
            print(json.dumps(row), flush=True)


def derivatives_and_reciprocity():
    center = np.array([-.15, .099])
    radii = np.array([.21, .47])
    epsilon = np.array([1, 4.6+.13j, 1])
    tx, rx = 2.6*ring(6, .04), 2.8*ring(9, .31)
    normal = ring(24)
    controls, eps = layered_boundaries(radii, epsilon, center, len(normal))
    rng = np.random.default_rng(10004)
    shape = [np.stack([.07*normal, np.broadcast_to([.037, -.11], normal.shape),
                       .05*normal*np.cos(3*np.arctan2(normal[:, :1], normal[:, 1:]))])
             for _ in controls]
    material = np.array([[0, 0, 0], [0, 1.3+0.07j, 0], [0, .3-.09j, 0]])
    gains = np.exp(1j * np.arange(len(tx))*.35)
    out = []
    for pol in ("TM", "TE"):
        for kind in ("point", "far"):
            spec = Ports(tx, rx if kind == "point" else rx/2.8, pol,
                         source_kind="point", receiver_kind="finite" if kind == "point"
                         else "far", source_gains=gains)
            start = perf_counter()
            signal, sensitivity = value_jac(controls, eps, K, spec, shape, material)
            elapsed = perf_counter()-start
            cotangent = rng.normal(size=signal.shape) + 1j*rng.normal(size=signal.shape)
            _, vjp = value_vjp(controls, eps, K, spec, cotangent, shape, material)
            vjp_ref = np.einsum("rs,rsp->p", cotangent.conj(), sensitivity).real
            row = dict(test=f"derivative_{kind}", pol=pol,
                       jac_seconds=elapsed, adjoint_rel=relative(vjp,vjp_ref), fd={})
            for step in (1e-3, 1e-4, 1e-5, 1e-6):
                errors = []
                for i in range(len(material)):
                    plus = [replace(c, points=c.points+step*s[i])
                            for c, s in zip(controls, shape)]
                    minus = [replace(c, points=c.points-step*s[i])
                             for c, s in zip(controls, shape)]
                    dp = value(plus, eps+step*material[i], K, spec)
                    dm = value(minus, eps-step*material[i], K, spec)
                    errors.append(relative((dp-dm)/(2*step), sensitivity[..., i]))
                row["fd"][str(step)] = errors
            out.append(row)
            print(json.dumps(row), flush=True)
        rxvec, txvec = tangent(rx)/2.8, tangent(tx)/2.6
        if pol == "TM":
            p1 = Ports(tx, rx, pol, source_kind="point")
            p2 = Ports(rx, tx, pol, source_kind="point")
        else:
            p1 = Ports(tx, rx, pol, source_kind="dipole", receiver_directions=rxvec,
                       source_directions=-tx/2.6)
            p2 = Ports(rx, tx, pol, source_kind="dipole", receiver_directions=txvec,
                       source_directions=-rx/2.8)
        result = dict(test="reciprocity_point", pol=pol, error=relative(
            value(controls, eps, K, p1), value(controls, eps, K, p2).T))
        out.append(result)
        print(json.dumps(result), flush=True)
    return out



def polygon_direction():
    """Verify vertex transport at fixed corner connectivity and panel grading."""
    first = np.array([[-.61, -.27], [-.19, -.29], [-.29, -.041],
                      [-.14, .23], [-.56, .27]])
    second = np.array([[.061, -.22], [.4, -.17], [.09, .21]])
    boundaries = [Boundary(p, j+1, kind="polygon", panels=3*len(p), grading=2.2)
                  for j, p in enumerate((first, second))]
    eps = np.array([1, 4.1, 6.2])
    rng = np.random.default_rng(654)
    dr = [rng.normal(size=(2, len(p), 2))*.037 for p in (first, second)]
    de = np.array([[0, 0, 0], [0, .73, -.41]])
    results = []
    for pol in ("TM", "TE"):
        ports = Ports(ring(6, .27), 2.1*ring(11, .61), pol)
        _, jac = value_jac(boundaries, eps, K, ports, dr, de)
        row = dict(test="corner_vertex_direction", pol=pol, fd={})
        for h in (1e-3, 1e-4, 1e-5, 1e-6):
            results_at_step = []
            for i in range(len(de)):
                plus = [replace(b, points=b.points+h*v[i]) for b,v in zip(boundaries, dr)]
                minus = [replace(b, points=b.points-h*v[i]) for b,v in zip(boundaries, dr)]
                signal_plus = value(plus, eps+h*de[i], K, ports)
                signal_minus = value(minus, eps-h*de[i], K, ports)
                results_at_step.append(relative((signal_plus-signal_minus)/(2*h), jac[..., i]))
            row["fd"][str(h)] = results_at_step
        results.append(row)
        print(json.dumps(row), flush=True)
    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subset", choices=("all", "layer", "derivative", "polygon"), default="all")
    args = p.parse_args()
    rows, arrays = [], {}
    if args.subset in ("all", "layer"):
        for test in (
            ("offset_disk", np.array([.13, -.03]), [.44], [4.0, 1.0],
             [12, 24, 48], "plane"),
            ("large_high_contrast_disk", np.array([.24, -.08]), [1.25], [7.8, 1.0],
             [20, 36, 56], "plane"),
            ("double_shell_air_core", np.array([.115, -.065]), [.15, .36, .53],
             [1.0, 5.6, 2.45, 1.0], [16, 24, 36], "point"),
        ):
            audit_layer(test, rows, arrays)
    if args.subset in ("all", "derivative"):
        rows.extend(derivatives_and_reciprocity())
    if args.subset in ("all", "polygon"):
        rows.extend(polygon_direction())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"bie_verify_{args.subset}.json").write_text(json.dumps(rows, indent=2)+"\n")
    if arrays:
        np.savez_compressed(args.out / f"bie_verify_{args.subset}.npz", **arrays)


if __name__ == "__main__":
    main()
