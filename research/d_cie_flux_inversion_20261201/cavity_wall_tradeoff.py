"""Local cavity and wall perturbation test on the common coarse Maxwell operator."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np
from scipy import linalg, optimize

from score_offline import ROOT, material_chi_system, original_operator, read_npz, norm


def tradeoff(data, output):
    rows = []
    for object_id in (f"dfi26-{index:03d}" for index in range(1, 5)):
        fields = ("truth", "material_fraction", "void_strict", "n", "side", "k")
        ref = read_npz(data / "offline" / f"{object_id}.npz", fields)
        chi = ref["truth"] - 1
        wall_level = chi.max()
        fill = np.where(ref["void_strict"], 0.10 * wall_level, 0.0)
        wall = (ref["material_fraction"] > 0) & ~ref["void_strict"]
        lower = np.maximum(-chi[wall], -0.20 * wall_level)
        upper = np.minimum(7 - chi[wall], 0.20 * wall_level)
        n, side, k = int(ref["n"]), float(ref["side"]), float(ref["k"])
        op, green = original_operator(n, side, k)
        system, material = material_chi_system(chi, green)
        factors = linalg.lu_factor(system, check_finite=False, overwrite_a=True)
        for aperture in ("full", "half"):
            case = data / "train" / f"{object_id}__{aperture}__n10.npz"
            fit = read_npz(case, ("theta", "rx_xy", "rx_pol"))
            incident = op.incident(fit["theta"]).reshape(2 * n * n, -1)
            receiver = op.receivers(fit["rx_xy"], fit["rx_pol"])
            field = linalg.lu_solve(factors, incident, check_finite=False)
            measured = receiver @ (material[:, None] * field)
            # dP satisfies (I−χG)dP=(dχ)E. The transpose solve maps
            # receiver rows through the same tangent without conjugation.
            current_system = np.eye(2 * n * n, dtype=complex) - material[:, None] * green
            distorted_receiver = linalg.solve(current_system.T, receiver.T, assume_a="gen",
                                               check_finite=False).T
            jacobian = np.einsum("rpc,pcs->rsp", distorted_receiver.reshape(len(receiver), -1, 2),
                                 field.reshape(n * n, 2, -1), optimize=True).reshape(-1, n * n)
            signal = jacobian @ fill.ravel()
            nuisance = jacobian[:, wall.ravel()]
            real_nuisance = np.vstack((nuisance.real, nuisance.imag))
            negative_signal = -np.r_[signal.real, signal.imag]
            result = optimize.lsq_linear(real_nuisance, negative_signal, bounds=(lower, upper),
                                         lsq_solver="exact", tol=1e-10, max_iter=150)
            edit = fill.copy()
            edit[wall] = result.x

            def exact(delta):
                matrix, changed = material_chi_system(chi + delta, green)
                e_new = linalg.solve(matrix, incident, assume_a="gen", check_finite=False)
                return receiver @ (changed[:, None] * e_new)

            isolated = exact(fill)
            combined = exact(edit)
            rows.append({
                "object": object_id, "aperture": aperture, "wall_chi": wall_level,
                "cavity_cells": int(np.count_nonzero(fill)), "nuisance_wall_cells": int(wall.sum()),
                "linear_fill_relative": norm(signal) / norm(measured),
                "linear_compensated_relative": norm(result.fun) / norm(measured),
                "nonlinear_fill_relative": norm(isolated - measured) / norm(measured),
                "nonlinear_compensated_relative": norm(combined - measured) / norm(measured),
                "wall_change_rms_over_peak": norm(result.x) / np.sqrt(wall.sum()) / wall_level,
                "fit_status": int(result.status),
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation/cavity_wall_tradeoff.csv")
    args = parser.parse_args()
    tradeoff(args.data, args.output)
