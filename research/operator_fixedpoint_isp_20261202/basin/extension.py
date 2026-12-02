"""Fixed small restart replay to distinguish slow finite-budget progress."""
import numpy as np

from analytic import cylinder, slab
from experiment import (CAPS, FOLDER, METHODS, NSTART, best_in_prefix,
                        classify, material_error, write_json)
from methods import run


def study(case):
    data = case.reference(case.truth)
    axes = [np.linspace(0., u, NSTART) for u in case.op.upper]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    d = np.linalg.norm((mesh - case.truth) / case.op.upper, axis=-1)
    d[d < 1e-12] = np.inf
    selected_starts = [case.truth + [.09, -.12], mesh[np.argmin(d)],
                       case.op.upper * [.75, .25]]
    rows = []
    for label, seed in zip(("truth_offset", "nearest_nontruth_grid", "fixed_remote"),
                           selected_starts):
        for method in METHODS:
            audit, cost = run(case.op, data, seed, method, wall_cap=.90, max_steps=2400,
                              data_tolerance=9e-8)
            path = np.array([(*h[:-1], *h[-1]) for h in audit])
            revision = []
            for cap in (*CAPS, .9):
                r = best_in_prefix(path, 0, cap)
                err = material_error(r[3:], case)
                revision.append(dict(cap=cap, difference=float(r[2]), matrel=err,
                                     wall_audited=float(r[0]), point=r[3:].tolist(),
                                     strict=classify(err, r[2]) == 1))
            norm = np.linalg.norm(data)
            best = np.array(revision[-1]["point"])
            exact = float(np.linalg.norm(case.reference(best)-data) / norm)
            rows.append(dict(method=method, seed=seed.tolist(), seed_kind=label,
                             exact_final=exact, audits=revision, **cost))
    return rows


if __name__ == "__main__":
    for label, make in (("slab", slab), ("cylinder", cylinder)):
        write_json(FOLDER / label / "extension.json", study(make()))
