"""Check online run completeness, numerical identities and legal selection."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from scipy import linalg

from invert_online import BORN_OBJECTS, METHODS, ROOT, JointSolver, Physics, text_json


def numerical_checks(path):
    rng = np.random.default_rng(42)
    with np.load(path, allow_pickle=False) as info:
        p = Physics(info)
        solver = JointSolver(p, "d_flux_soft", float(info["noise_level"]))
    field = rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape)
    coefficients = rng.normal(size=solver.z.shape) + 1j * rng.normal(size=solver.z.shape)
    u = np.vdot(solver.space.apply(coefficients, 0), field)
    v = np.vdot(coefficients, solver.space.adjoint(field, 0))
    Lx = solver.hodge.longitudinal(field)
    m = rng.uniform(.3, .6, (p.n, p.n))
    direction = rng.normal(size=m.size)
    direction /= np.linalg.norm(direction)
    J, E = solver.current, solver.field
    h = 1e-5
    f, df = solver.state_mat(m.ravel(), 1, J, E)
    fp = solver.state_mat(m.ravel() + h * direction, 1, J, E)[0]
    fm = solver.state_mat(m.ravel() - h * direction, 1, J, E)[0]
    directional = np.dot(direction, df)
    dense, _, mismatch, factors = p.source_state(m, keep_factors=True)
    gmres, flags = p.op.solve(1 + m, p.inc, rtol=1e-11)
    tangent = linalg.lu_solve(
        factors, np.repeat(direction, 2)[:, None] * dense.reshape(p.nf, -1),
        check_finite=False,
    )
    yp = p.source_state(m + h * direction.reshape(m.shape))[1]
    ym = p.source_state(m - h * direction.reshape(m.shape))[1]
    deriv = p.S @ tangent
    checks = dict(
        soft_adjoint_rel=float(abs(u - v) / max(abs(u), abs(v), 1e-300)),
        hodge_idempotence_rel=float(np.linalg.norm(solver.hodge.longitudinal(Lx) - Lx) /
                                    np.linalg.norm(Lx)),
        material_directional_finite_difference_rel=float(
            abs(directional - (fp - fm) / (2 * h)) / max(abs(directional), 1e-300)),
        physical_lu_vs_gmres_field_rel=float(np.linalg.norm(dense - gmres) /
                                            np.linalg.norm(gmres)),
        physical_lu_state_rel=mismatch,
        gmres_worst_state_rel=max(x["relative_residual"] for x in flags),
        dbim_tangent_finite_difference_rel=float(
            np.linalg.norm((yp - ym) / (2 * h) - deriv) / np.linalg.norm(deriv)),
    )
    if (not all(np.isfinite(x) for x in checks.values()) or
            checks["material_directional_finite_difference_rel"] > 1e-5 or
            checks["dbim_tangent_finite_difference_rel"] > 1e-5 or
            max(x for k, x in checks.items() if "finite_difference" not in k) > 1e-8):
        raise RuntimeError(f"Numerical verification failed: {checks}")
    return checks


BORN_METHODS = ("e_cie1_soft", "d_pullback_soft", "d_flux_soft")


def verify(inputs, output, methods=METHODS, include_born=True):
    expected = {}
    for path in inputs:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        case = path.stem
        for method in methods:
            expected[(case, method, "constant")] = sha
            if (include_born and method in BORN_METHODS and case.split("__")[0] in {f"dfi26-{key}" for key in BORN_OBJECTS}
                    and case.endswith("__n10")):
                expected[(case, method, "born")] = sha
    missing = []
    costs = defaultdict(list)
    checkpoints = Counter()
    identities = []
    direct_pullback_rel_max = 0.0
    for (case, method, init), sha in expected.items():
        folder = output / case / method / init
        if not (folder / "receipt.json").is_file():
            missing.append(str(folder.relative_to(output)))
            continue
        r = json.loads((folder / "receipt.json").read_text())
        rows = r["audits"]
        key = (case, method, init)
        if (r["obs_id"], r["method"], r["init"]) != key or r["observation_sha256"] != sha:
            raise ValueError(f"Identity or input hash discrepancy at {key}")
        trace = [json.loads(line) for line in (folder / "iterations.jsonl").read_text().splitlines()]
        if [x["step"] for x in trace] != list(range(1, r["raw_step"] + 1)):
            raise ValueError(f"Discontinuous iteration trace at {key}")
        direct_pullback_rel_max = max(direct_pullback_rel_max,
                                      max((x.get("pullback_rel", 0.) for x in trace), default=0.))
        valid = [i for i, row in enumerate(rows) if row["ended_wall"] <= r["wall_budget_seconds"]]
        best = min(valid, key=lambda i: rows[i]["physical_score"]) if valid else None
        for row in rows:
            if (row["ended_wall"] < row["started_wall"] or row["state_relative_residual"] > 1e-8
                    or row["within_wall_budget"] != (row["ended_wall"] <= r["wall_budget_seconds"])):
                raise ValueError(f"Invalid physical audit at {key}, step {row['step']}")
        if r["selected_index"] != best or not np.all(np.diff([x["ended_wall"] for x in rows]) >= 0):
            raise ValueError(f"Audit selection or chronology discrepancy at {key}")
        with np.load(folder / "snapshots.npz", allow_pickle=False) as a:
            if not np.array_equal(a["step"], [row["step"] for row in rows]):
                raise ValueError(f"Snapshot trace discrepancy at {key}")
            if best is not None and (not np.array_equal(a["chi"][best], a["selected_chi"]) or
                                     not np.array_equal(a["pred_fit"][best], a["selected_pred_fit"])):
                raise ValueError(f"Selected array discrepancy at {key}")
            if not all(np.all(np.isfinite(a[k])) for k in ("chi", "pred_fit", "raw_chi")):
                raise ValueError(f"Nonfinite archival array at {key}")
            if method == "d_pullback_soft":
                ecase = output / case / "e_cie1_soft" / init / "snapshots.npz"
                if ecase.is_file():
                    with np.load(ecase, allow_pickle=False) as b:
                        _, idx_a, idx_b = np.intersect1d(a["step"], b["step"], return_indices=True)
                        chi = np.max(np.abs(a["chi"][idx_a] - b["chi"][idx_b]))
                        pred = np.max(np.abs(a["pred_fit"][idx_a] - b["pred_fit"][idx_b]))
                    identities.append((init, float(chi), float(pred)))
        costs[method].append((r["end_to_end_wall"], r["end_to_end_cpu"], r["steps_completed"]))
        checkpoints[(method, r["status"])] += 1
    summary = {}
    for method, rows in costs.items():
        cost = np.array(rows)
        summary[method] = dict(
            runs=len(rows), statuses={status: n for (arm, status), n in checkpoints.items()
                                      if arm == method},
            wall_min_median_max=np.quantile(cost[:, 0], [0, .5, 1]).tolist(),
            cpu_min_median_max=np.quantile(cost[:, 1], [0, .5, 1]).tolist(),
            completed_outer_steps=sorted(set(cost[:, 2].astype(int).tolist())),
        )
    eps = max((x[1] for x in identities), default=None)
    ports = max((x[2] for x in identities), default=None)
    identity_by_init = {}
    for init in {x[0] for x in identities}:
        pair = np.array([(chi, ports) for kind, chi, ports in identities if kind == init])
        identity_by_init[init] = dict(pairs=len(pair), max_chi_abs=float(max(pair[:, 0])),
                                     max_fit_abs=float(max(pair[:, 1])))
    return dict(expected=len(expected), found=len(expected) - len(missing), missing=missing,
                methods=summary, pullback_pairs=len(identities), pullback_max_chi_abs=eps,
                pullback_max_fit_abs=ports, pullback_by_initialization=identity_by_init,
                direct_pullback_residual_rel_max=direct_pullback_rel_max)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "online")
    parser.add_argument("--receipt", type=Path, default=ROOT / "results" / "online_receipt.json")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--no-born", action="store_true")
    parser.add_argument("--expected-observations", type=int, default=96)
    ns = parser.parse_args()
    paths = sorted(ns.input.glob("*.npz"))
    if len(paths) != ns.expected_observations:
        parser.error(f"Expected {ns.expected_observations} fit observations; found {len(paths)}")
    report = verify(paths, ns.runs, ns.methods, include_born=not ns.no_born)
    report["machine"] = {name: value for name, value in platform.uname()._asdict().items()
                         if name != "node"}
    report["numerical_checks"] = numerical_checks(paths[0])
    text_json(ns.receipt, report)
    print(f'{report["found"]}/{report["expected"]} finished; {report["pullback_pairs"]} pullback pairs')
    if report["missing"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
