"""Small synthetic smoke checks, independent of the five study observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import optimize

from coarse import Coarse
from inverse import _Joint, _project, polish, run
from materials import Material


def check_current(model, y, rng):
    checks = {}
    for method, radius in (("som", None), ("cie_i", 3)):
        current = _Joint(model, y, method, 0.05, {})
        left, right = [
            rng.normal(size=current.p.shape) + 1j * rng.normal(size=current.p.shape)
            for _ in range(2)
        ]
        lhs = np.vdot(left, current._apply(right, radius))
        rhs = np.vdot(current._adjoint(left, radius), right)
        error = float(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12))
        assert error < 1e-11
        basis = Material(model.n, "pulse")
        fit = run(model, basis, y, method, "constant", 0.05, max_iter=4)
        leakage = float(np.linalg.norm(current.vh @ (fit.last_aux_current - current.p))
                        / np.linalg.norm(current.p))
        assert leakage < 1e-11
        checks[method] = {"current_adjoint_relative_error": error, "dpcs_leakage": leakage}
    return checks


def check_projection(basis, rng):
    target = basis.encode(np.full(basis.n**2, .08)) + rng.normal(size=basis.dim) * .18
    assert basis.decode(target).min() < 0.0
    c, gap = _project(basis, target, iterations=192)

    def objective(z):
        delta = z - target
        return .5 * float(delta @ delta), delta

    reference = optimize.minimize(
        objective, basis.encode(np.ones(basis.n**2)), method="SLSQP", jac=True,
        constraints=optimize.LinearConstraint(basis.Q, 0., 6.5),
        options={"maxiter": 250, "ftol": 1e-12},
    )
    gap_observed = objective(c)[0] - float(reference.fun)
    m = basis.decode(c)
    assert m.min() >= -1e-10 and m.max() <= 6.5 + 1e-10
    assert reference.success and -1e-8 <= gap_observed <= gap + 1e-8
    return {
        "computed_objective": objective(c)[0], "reference_objective": float(reference.fun),
        "observed_gap": gap_observed, "certified_gap": gap, "min_chi": float(m.min()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(40351)
    n = 16
    theta = .06 + np.arange(6) * (2 * np.pi / 6)
    angles = .09 + np.arange(11) * (2 * np.pi / 11)
    rx = 2.3 * np.column_stack((np.cos(angles), np.sin(angles)))
    polarization = np.column_stack((-np.sin(angles), np.cos(angles)))
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    toy = (1.1 * np.exp(-7.1 * (x - .23)**2 - 5.1 * (y + .29)**2)).ravel()
    bases = [Material(n, "pulse"), Material(n, "fourier"),
             Material(n, "haar", np.r_[0, np.arange(12, 92)])]
    report = {"grid": n, "material": "toy offset elliptical bump", "forward": {},
              "projections": {b.kind: check_projection(b, rng) for b in bases[1:]}}
    for pol, operator in (("TM", "pulse"), ("TE", "pulse"), ("TE", "rt0")):
        model = Coarse(pol, n, 2., 2 * np.pi, theta, rx, polarization, method=operator)
        data = model.forward(toy).y
        rows = []
        for basis in bases:
            for method in ("som", "cie_i", "dbim"):
                for style in ("constant", "born"):
                    result = run(model, basis, data, method, style, .05, max_iter=4)
                    scores = [a["train_rel"] for a in result.audits]
                    best = int(np.argmin(scores))
                    assert result.best_iteration == result.audits[best]["iteration"]
                    assert all(a["eligible"] and a["span_residual"] < 1e-10 for a in result.audits)
                    assert result.last_m.min() > -1e-10 and result.last_m.max() < 6.5 + 1e-10
                    np.testing.assert_allclose(result.m, result.audit_materials[best])
                    np.testing.assert_allclose(model.forward(result.m).y, result.audit_predictions[best])
                    rows.append(dict(
                        basis=basis.kind, method=method, style=style, initial_train_rel=scores[0],
                        best_train_rel=scores[best], best_iteration=result.best_iteration,
                        original_solves=result.stats["original_solves"],
                    ))
            refined = polish(model, basis, data, result.m, max_iter=3)
            assert refined.audits[-1]["train_rel"] <= refined.audits[0]["train_rel"] + 1e-12
            rows.append(dict(
                basis=basis.kind, method="physical_polish", style="supplied_offline",
                initial_train_rel=refined.audits[0]["train_rel"],
                best_train_rel=min(a["train_rel"] for a in refined.audits),
                best_iteration=refined.best_iteration, original_solves=refined.stats["original_solves"],
            ))
        report["forward"][f"{pol}_{operator}"] = {"current_qa": check_current(model, data, rng),
                                                  "runs": rows}
    data = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        args.output.write_text(data)


if __name__ == "__main__":
    main()
