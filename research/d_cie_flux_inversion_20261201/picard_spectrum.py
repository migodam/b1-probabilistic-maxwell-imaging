"""Offline complete active-space Picard spectrum for two fixed shell materials."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg

from te_operator import TEOperator


def inspect(path):
    start = perf_counter()
    with np.load(path) as data:
        material = data["truth"].copy()
        op = TEOperator(int(data["n"]), float(data["side"]), float(data["k"]))
        oid = str(data["object_id"])
    chi = np.repeat((material - 1).ravel(), 2)
    rows = np.flatnonzero(chi)
    cols = np.arange(chi.size)
    iy, ix, component = np.unravel_index(cols, (op.n, op.n, 2))
    # In (xx,xy,yy) storage the pair of Cartesian component indices sums to the plane number.
    g = op.kernel[iy[rows, None] - iy + op.n - 1, ix[rows, None] - ix + op.n - 1,
                  component[rows, None] + component]
    rng = np.random.default_rng(2601)
    probe = rng.standard_normal(chi.size) + 1j * rng.standard_normal(chi.size)
    official = op.apply(probe.reshape(op.n, op.n, 2)).ravel()[rows]
    same_action = np.linalg.norm(g @ probe - official) / np.linalg.norm(official)
    assert same_action < 5e-14
    report = []
    for beta in (0., .5, 1., 6.):
        spectral_rows = g.copy()
        spectral_rows[np.arange(len(rows)), rows] += beta
        spectral_rows *= (chi[rows] / (1 + beta * chi[rows]))[:, None]
        # Every vacuum row is zero; the remaining eigenvalues are precisely those
        # of the active square block. Keep all columns for the full Euclidean norm.
        active = np.ascontiguousarray(spectral_rows[:, rows])
        values, vectors = linalg.eig(active, check_finite=False)
        top = np.argmax(abs(values))
        v, lam = vectors[:, top], values[top]
        gram = spectral_rows @ spectral_rows.conj().T
        sigma = float(np.sqrt(linalg.eigvalsh(
            gram, subset_by_index=(len(rows) - 1, len(rows) - 1), check_finite=False
        )[0]))
        residual = np.linalg.norm(active @ v - lam * v) / (sigma * np.linalg.norm(v))
        report.append({"beta": beta, "spectral_radius": float(abs(lam)),
                       "largest_modulus_eigenvalue_re_im": [float(lam.real), float(lam.imag)],
                       "full_domain_2norm": sigma, "largest_eigenpair_relative_residual": float(residual),
                       "number_strictly_outside_unit_disk": int(np.sum(abs(values) > 1 + 1e-10))})
    return {"object_id": oid, "input": path.name, "coarse_grid": op.n,
            "eps_min_max": [float(material.min()), float(material.max())],
            "full_dofs": chi.size, "active_dofs": len(rows),
            "dense_fft_check_relative": float(same_action), "beta_tests": report,
            "wall_seconds": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dir", type=Path,
                        default=Path(__file__).parent / "data" / "offline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {
        "scope": "Two fixed, labelled materials, no online material selection; picard dynamics only",
        "operator": "Common coarse nonperiodic dyadic, constant-cell equivalent disk in TEOperator",
        "matrix": "T_beta = diag(chi/(1+beta*chi)) (G+beta I)",
        "method": "All active eigenpairs by dense complex LAPACK and full-domain norm from the largest eigenvalue of T T*. Vacuum eigenvalues zero. Floating-point, no interval enclosure.",
        "shells": [inspect(args.offline_dir / name) for name in ("dfi26-001.npz", "dfi26-004.npz")],
    }
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
