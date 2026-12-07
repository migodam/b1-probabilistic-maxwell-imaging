"""Cross-check the weakest retained Fisher direction against angular degree 10."""

import json
from time import perf_counter

import numpy as np

import thin_layer as t


def summary(matrix):
    target, nuisance = matrix[:, :3], matrix[:, 3:]
    restricted, _ = t.complement(nuisance, target)
    wall, _ = t.complement(np.column_stack((nuisance, target[:, 1:])), target[:, 0])
    return np.linalg.svd(restricted, compute_uv=False)[-1], np.linalg.norm(wall), wall


def run():
    start = perf_counter()
    old = t.control_geometry(2)
    eps, core = [complex(*x) for x in old["epsilon"]]
    directions = {"base": (1., t.POSITIONS), "historic_new": t.EXTRA["upper"], "oblique": t.EXTRA["oblique"]}
    combined = {"base": ("base",), "repeat": ("base", "base"),
                "historic_new": ("base", "historic_new"), "oblique": ("base", "oblique")}
    grid = t.trace_grid(10, rule=25)
    high, rows = {}, []
    with np.load(t.HERE / "thin_layer_raw.npz", allow_pickle=False) as saved:
        for h in (1 / 16, 1.):
            outer, inner, gap, dg = t.warped_interfaces(grid, old, h)
            for group, (freq, pos) in directions.items():
                tx, pol = t.polar_modes(pos)
                model = t.Transmission([outer, inner], [eps, core], grid, t.K * freq,
                                       np.asarray(old["centre"]), tx, pol, -tx, pol)
                j = t.exact_jacobian(model, outer, inner, gap, dg, h, eps, grid)
                high[f"{group}_{h:g}_jac"] = t.pack(j)
            for name, groups in combined.items():
                keys = [f"{g}_{h:g}_jac" for g in groups]
                s8, w8, v8 = summary(np.vstack([saved[k] for k in keys]))
                s10, w10, v10 = summary(np.vstack([high[k] for k in keys]))
                row = dict(h=h, acquisition=name, smallest_L8=float(s8), smallest_L10=float(s10),
                           smallest_relative_change=float(abs(s10 / s8 - 1)), wall_L8=float(w8),
                           wall_L10=float(w10), wall_relative_change=float(abs(w10 / w8 - 1)),
                           wall_direction_relative_change=float(np.linalg.norm(v10 - v8) / w10))
                rows.append(row)
                print(row, flush=True)
            data = dict(old_object=old["surfaces"], degree=10, nodes=len(grid.weight),
                        elapsed_seconds=perf_counter() - start, entries=rows)
            (t.HERE / "finite_convergence.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            np.savez_compressed(t.HERE / "finite_convergence_raw.npz", **high)


if __name__ == "__main__":
    run()
