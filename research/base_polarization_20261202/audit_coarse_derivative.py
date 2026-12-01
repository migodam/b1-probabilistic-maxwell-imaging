"""Independent FD tangent / complex-adjoint checks with no study specimen."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from coarse import Coarse


def relative(estimate, exact):
    return float(np.linalg.norm(estimate - exact) / np.linalg.norm(exact))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reproduced_review') / (Path(__file__).stem + '.json'))
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    k = 2 * np.pi
    theta = np.array([.19, .57, 2.63, 5.71])
    phi = np.linspace(0, 2 * np.pi, 9, endpoint=False) + .09
    rx = 2.3 * np.column_stack((np.cos(phi), np.sin(phi)))
    rxp = np.column_stack((-np.sin(phi), np.cos(phi)))
    n = 9
    rng = np.random.default_rng(731042)
    y, x = np.mgrid[:n, :n]
    # Smooth, asymmetric material strictly inside the box; no supervised labels.
    material = (.45 + np.exp(-((x-3)**2 + 1.4 * (y-6)**2) / 5)).ravel()
    direction = rng.normal(size=material.size)
    direction /= np.sqrt(np.mean(direction**2))
    results = []
    for pol, state in (("TM", "pulse"), ("TE", "pulse"), ("TE", "rt0")):
        w0, c0 = perf_counter(), process_time()
        op = Coarse(pol, n, 2., k, theta, rx, rxp, method=state)
        sol = op.forward(material, jac=True)
        jv = sol.jac @ direction
        errors = {}
        for step in (1e-2, 1e-3, 1e-4, 1e-5):
            fd = (op.forward(material + step * direction).y
                  - op.forward(material - step * direction).y) / (2 * step)
            errors[str(step)] = relative(fd, jv)
        p = rng.normal(size=op.B.shape) + 1j * rng.normal(size=op.B.shape)
        dual = rng.normal(size=op.B.shape) + 1j * rng.normal(size=op.B.shape)
        lhs = np.vdot(dual, op.green(p))
        rhs = np.vdot(op.green(dual, adjoint=True), p)
        green_adj_err = abs(lhs-rhs) / max(abs(lhs), abs(rhs))
        results.append(dict(pol=pol, state=state, n=n, direction_rms=1.,
                            centered_derivative_relative_errors=errors, green_adjoint_relative_error=float(green_adj_err),
                            relative_solver_residual=sol.residual,
                            wall_seconds=perf_counter()-w0, process_seconds=process_time()-c0))
        if errors["1e-05"] > 5e-7 or green_adj_err > 1e-11 or sol.residual > 1e-11:
            raise AssertionError(results[-1])
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    main()
