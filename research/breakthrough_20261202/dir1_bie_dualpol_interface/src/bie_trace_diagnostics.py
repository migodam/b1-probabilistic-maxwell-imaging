"""Offline near-interface stress diagnostic on the archived BIE endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from shapely import contains_xy
from shapely.geometry import Polygon

import bie
from bie import Boundary, Ports, solve_state
from bie_endpoint_audit import read_npz


def region_ids(regions, points):
    ids = np.zeros(len(points), dtype=int)
    for i in sorted(range(len(regions)), key=lambda j: regions[j].area, reverse=True):
        ids[contains_xy(regions[i], points)] = i+1
    return ids


def curve_data(points):
    n = len(points)
    spline = CubicSpline(np.arange(n+1), np.vstack((points, points[0])), bc_type="periodic")
    polygon = Polygon(spline(np.linspace(0, n, 512*n, endpoint=False)))
    t = np.linspace(0, n, max(16, 2*n), endpoint=False) + .0623
    xy, dx, ddx = spline(t), spline(t, 1), spline(t, 2)
    speed = np.linalg.norm(dx, axis=1)
    normal = np.column_stack((dx[:, 1], -dx[:, 0]))/speed[:, None]
    normal *= np.sign(polygon.exterior.is_ccw-.5)
    curvature = np.abs(dx[:, 0]*ddx[:, 1]-dx[:, 1]*ddx[:, 0])/speed**3
    return dict(polygon=polygon, xy=xy, normal=normal, curvature=curvature,
                weights=speed * n / len(t))


def jumps(loops, parents, state, step):
    total = np.zeros((3, 4))
    counts = np.zeros(3, dtype=int)
    polygons = [l["polygon"] for l in loops]
    skips = 0
    for row, loop in enumerate(loops, start=1):
        xy, n = loop["xy"], loop["normal"]
        valid = np.ones(len(xy), dtype=bool)
        fields = []
        for side, expected in ((-1, row), (1, int(parents[row-1]))):
            result = []
            for d in (2*step, step):
                x = xy + side*d*n
                ids = region_ids(polygons, x)
                valid &= ids == expected
                # Explicit continuation lets the same point set be audited
                # before and after membership filtering.
                try:
                    u, g = state.field(x, regions=expected)
                except ValueError:
                    skips += 1
                    trial = x + 0.013*d*n
                    u, g = state.field(trial, regions=expected)
                q = np.einsum("nsi,ni->ns", g, n)/state.medium.a[expected]
                result.append((u,q))
            fields.append(tuple(2*near-away for near, away in zip(result[1], result[0])))
        ul, ql = fields[0]
        ur, qr = fields[1]
        regular = valid & (2*step*loop["curvature"] < .1)
        for index, mask in enumerate((np.ones(len(xy), dtype=bool), valid, regular)):
            factor = (1. if index == 0 else loop["weights"][mask, None])
            terms = ((ul[mask]-ur[mask]), (ql[mask]-qr[mask]), ul[mask], ur[mask],
                     ql[mask], qr[mask])
            a, b, c, d, e, f = [np.sum(np.abs(g)**2 * factor) for g in terms]
            total[index] += [a, b, .5*(c+d), .5*(e+f)]
            counts[index] += np.sum(mask)
    data = {"offset": step, "point_shift_retries": skips}
    for tag, metrics, ct in zip(("all_unweighted", "correct_side_arc_weighted",
                                 "regular_side_arc_weighted"), total, counts):
        score = np.sqrt(metrics[:2]/np.maximum(metrics[2:], 1e-30))
        data[tag] = dict(points=int(ct), scalar_jump=float(score[0]), flux_jump=float(score[1]))
    return data


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--case", nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--order", type=int, default=5)
    cli.add_argument("--near-multiplier", type=int, default=1,
                     help="Offline oversampling of only the close receiver-panel integral")
    args = cli.parse_args()
    if args.near_multiplier < 1:
        raise ValueError("Near-quad multiplier must be at least one")
    gauss = bie.gauss
    bie.gauss = lambda n: gauss(n*args.near_multiplier if n >= 16 else n)
    output = {}
    for alias in args.case:
        path = args.path/f"{alias}_replay.npz"
        record = read_npz(path)
        q = record["points"]
        curves = [q[a:b] for a, b in zip(record["offsets"][:-1], record["offsets"][1:])]
        eps, parents, panels = [record[key] for key in ("epsilon", "parent", "panels")]
        k = 2*np.pi
        loops = [curve_data(p) for p in curves]
        b = [Boundary(p, j+1, int(parents[j]), panels=int(panels[j]))
             for j, p in enumerate(curves)]
        values = {}
        for pol in ("TM", "TE"):
            ports = Ports(record["incident_directions"], record["receiver_points"],
                          pol, receiver_directions=record["receiver_vectors"])
            state = solve_state(b, eps, k, ports, args.order)
            values[pol] = [jumps(loops, parents, state, step) for step in
                           (2e-4, 7.5e-4, 2e-3, 5e-3)]
        output[alias] = values
        print(alias, values, flush=True)
    args.out.write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
