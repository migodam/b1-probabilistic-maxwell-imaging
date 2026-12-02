"""Offline-only forward qualification against historical independent FVM observations."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from bie import Boundary, Ports, solve_state


ROOT = Path(__file__).resolve().parents[4]
LEGACY_CODE = ROOT / "research" / "base_polarization_20261202"
sys.path.insert(0, str(LEGACY_CODE))
from materials import (CAVITY, DISKS, K, OUTER_SHELL, POLYGON, STRIPS,
                       acquisition)


def unit_angle(angle):
    return np.column_stack((np.cos(angle), np.sin(angle)))


def ellipse(parameters, controls):
    cx, cy, a, b, angle = parameters
    xy = unit_angle(np.arange(controls) * 2*np.pi/controls) * [a, b]
    direction = unit_angle(np.array([angle, angle+np.pi/2]))
    return xy @ direction + [cx, cy]


def legacy_boundaries(shape, resolution):
    """The original interfaces only, for offline independent forward replay."""
    n = (16, 28, 44, 60)[resolution]
    split = (3, 6, 10, 16)[resolution]

    def polygon(points, inside, outside=0):
        return Boundary(points, inside, outside, "polygon", len(points)*split, 2.7)

    if shape == "ellipse":
        return [Boundary(ellipse((.12, -.10, .55, .33, .41), n), 1)], [1, 4]
    if shape == "shell":
        outer = Boundary(ellipse(OUTER_SHELL, n), 1)
        return [outer, polygon(CAVITY, 2, 1)], [1, 6.4, 1]
    if shape == "corner_gap":
        return [polygon(points, i) for i, points in
                enumerate((POLYGON, *STRIPS), 1)], [1, 5.8, 6.8, 6.8]
    if shape == "sparse":
        return [Boundary(ellipse((x, y, r, r, 0), n), i)
                for i, (x, y, r, _) in enumerate(DISKS, 1)], [1, *[d[-1] for d in DISKS]]
    if shape == "gaussian":
        # One predetermined half-height interface, with a constant level equal
        # to the mean inside a 2D Gaussian's half-height region. This test has a
        # known material mismatch, even with its location and shape supplied.
        radius = np.sqrt(2*np.log(2))
        xy = ellipse((-.13, .12, .217*radius, .148*radius, -.52), n)
        return [Boundary(xy, 1)], [1, 1 + 2.25/(2*np.log(2))]
    raise ValueError(shape)


def relative(x, y):
    return float(np.linalg.norm(x-y)/np.linalg.norm(y))


def read_reference(root, shape, pol):
    name, = root.glob(f"bp2_20261202_{shape}_{pol}_*.npz")
    return np.load(name), name.stem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--legacy", type=Path, default=ROOT / ".artifacts" /
                   "base_polarization_20261202" / "run" / "offline")
    p.add_argument("--shapes", nargs="+", default=["ellipse", "shell", "corner_gap",
                                                    "sparse", "gaussian"])
    p.add_argument("--resolutions", nargs="+", type=int, default=[0, 1, 2])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    theta, rx, polvec, _, _ = acquisition()
    rows, arrays, fields = [], {}, {}
    for shape in args.shapes:
        for pol in ("TM", "TE"):
            ref, observation = read_reference(args.legacy, shape, pol)
            ports = Ports(unit_angle(theta), rx, pol, receiver_directions=polvec)
            before = None
            for i in args.resolutions:
                boundaries, epsilon = legacy_boundaries(shape, i)
                start = perf_counter()
                state = solve_state(boundaries, epsilon, K, ports, 4)
                prediction = state.prediction
                wall = perf_counter() - start
                train = np.ix_(ref["tx_train"], ref["rx_train"])
                unseen = np.ix_(ref["tx_out"], ref["rx_out"])
                clean = ref["clean"].T
                d = dict(observation=observation, shape=shape, pol=pol, resolution=i,
                         boundary_nodes=state.n, trace_unknowns=state.n*2,
                         relative_algebra_residual=state.residual, seconds=wall,
                         train=relative(prediction[train], clean[train]),
                         double_unseen=relative(prediction[unseen], clean[unseen]),
                         full=relative(prediction, clean),
                         fine_full_check=relative(ref["clean_check"].T, clean),
                         relative_previous=relative(before, prediction) if before is not None else None)
                rows.append(d)
                arrays[f"{shape}_{pol}_{i}"] = prediction
                before = prediction
                print(json.dumps(d), flush=True)
                if i == max(args.resolutions) and shape in ("shell", "corner_gap"):
                    name = args.legacy.parent / "preflight" / f"{shape}_{pol}_fields.npz"
                    if name.is_file():
                        with np.load(name) as previous:
                            result, data = audit_fields(previous, shape, state)
                        d.update(result)
                        fields.update({f"{shape}_{pol}_{key}": x for key, x in data.items()})
                del state
    np.savez_compressed(args.out/"bie_legacy_forward_ports.npz", **arrays)
    if fields:
        np.savez_compressed(args.out/"bie_legacy_forward_fields.npz", **fields)
    (args.out/"bie_legacy_forward.json").write_text(json.dumps(rows, indent=2)+"\n")


def audit_fields(old, shape, state):
    q, normal, measure = old["coords"], old["normal"], old["measure"]
    displ = old["interface_offset"]
    minus, plus = q - displ*normal, q + displ*normal
    pol = state.ports.pol
    source_indices = old["sources"]
    values = dict(coords=q, normal=normal, measure=measure)
    for prefix, x in (("minus", minus), ("plus", plus)):
        ids = state.geometry.regions_at(x)
        u, grad = state.field(x, regions=ids)
        epsilon = state.medium.epsilon[ids, None, None]
        if pol == "TM":
            electric = u[:, None, :]
            displacement = electric * epsilon
        else:
            displacement = (1j/state.medium.k0) * np.stack(
                (grad[:, :, 1], -grad[:, :, 0]), axis=1)
            electric = displacement / epsilon
        values[f"{prefix}_E"] = electric[:, :, source_indices]
        values[f"{prefix}_D"] = displacement[:, :, source_indices]
    stats = {}
    for prefix in ("minus", "plus"):
        for quantity in ("E", "D"):
            key = f"{prefix}_{quantity}"
            ref = old[f"truth_true_{key}"]
            scale = np.sqrt(measure)[:, None, None]
            stats[f"field_{key}"] = relative(values[key]*scale, ref*scale)
            values[f"fine_{key}"] = ref
    return stats, values


if __name__ == "__main__":
    main()
