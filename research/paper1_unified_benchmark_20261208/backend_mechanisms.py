"""Offline spectral and current-space diagnostics for the same TE/PEC targets.

True material enters here only. This program emits no inversion inputs.
"""

from argparse import ArgumentParser
import csv
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import eig, svd
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
from threadpoolctl import threadpool_limits

from backend_fit import BETAS, SPLIT_RANKS, Clock, fourier_basis, load_3d_metadata, one_sided_rsvd, receiver_split
from backend_models import STUDY, make_bands, source_modules
from rf_observation import TE_CASES, VECTOR_CASES, load_observation


def te_contrast(band, case):
    with source_modules("te"):
        geometry = import_module("geometry")
        integrated = import_module("vie").integrated_interface_material
    specimen = geometry.specimens()[case]
    physical = integrated(band.electric, lambda x, y: geometry.material(specimen, x, y), specimen[6])
    volt = physical.reshape(2, 2, band.spatial).transpose(2, 0, 1)
    return physical, volt


def pec_contrast(band, case):
    with source_modules("em"):
        make = import_module("phantoms").contrast
    with np.load(STUDY / "em" / "qualified" / "sealed" / f"{case}.npz", allow_pickle=False) as data:
        truth = {key[6:]: data[key] for key in data.files if key.startswith("truth_")}
    exact = make(band.fixture.points, truth, band.frequency)
    return exact, exact


def current_reference(band, physical, x):
    if band.components == 2:
        delta, total, residual, count = band.electric.total(physical, rtol=2e-9)
    else:
        delta, total, residual, count = band.fixture.state(physical, tolerance=2e-9)
    z = band.z_background + delta + band.hidden_series
    active = np.linalg.solve(z, np.eye(len(z))[:, band.active])
    fields = band.spatial_read(band.flatten_total(total) @ active)
    return band.spatial_write(x @ fields), float(residual), int(count)


def interaction_action(band, contrast, beta, columns):
    return band.spatial_write(contrast @ band.spatial_read(band.apply_green(columns) + beta * columns))


def spectral_radius(band, x, beta):
    shifted_contrast = np.linalg.solve(np.eye(band.components) + beta * x, x)

    def apply(vector):
        return interaction_action(band, shifted_contrast, beta, vector.reshape(-1, 1)).ravel()

    generator = np.random.default_rng(1513)
    seed = generator.standard_normal(band.dof) + 1j * generator.standard_normal(band.dof)
    op = LinearOperator((band.dof, band.dof), matvec=apply, dtype=complex)
    try:
        values, vectors = eigs(op, k=3, tol=3e-7, ncv=26, maxiter=180, v0=seed)
        converged = True
    except ArpackNoConvergence as error:
        values, vectors = error.eigenvalues, error.eigenvectors
        converged = False
    if not len(values):
        return None, None, False
    top = int(np.argmax(abs(values)))
    residual = np.linalg.norm(apply(vectors[:, top]) - values[top] * vectors[:, top])
    return float(abs(values[top])), float(residual), converged


def support_green(band, contrast, batch=8):
    """Assemble only the columns and rows on exactly nonzero material cells."""
    cells = np.any(contrast != 0, axis=(1, 2))
    # Spatial rows and component rows have different ordering in TE and 3D.
    # Use the solver conversion to sample the correct indices in both axes.
    active = band.spatial_read(np.arange(band.dof).reshape(-1, 1))[cells, :, 0].ravel()
    green = np.empty((len(active), len(active)), dtype=complex)
    for first in range(0, len(active), batch):
        index = active[first:first+batch]
        impulses = np.zeros((band.dof, len(index)), dtype=complex)
        impulses[index, np.arange(len(index))] = 1.
        green[:, first:first+len(index)] = band.apply_green(impulses)[active]
    return cells, active, green


def support_spectrum(band, x, beta, cells, active, green):
    """The full operator has block form [A B; 0 0] in support-first order."""
    if not len(active):
        return 0., 0., 0.
    material = np.linalg.solve(np.eye(band.components) + beta * x, x)
    raised = green + beta * np.eye(len(active))
    active_op = (material[cells] @ raised.reshape(-1, band.components, len(active))).reshape(raised.shape)
    values, vectors = eig(active_op, overwrite_a=True, check_finite=False)
    top = np.argsort(abs(values))[-4:][::-1]
    expanded = np.zeros((band.dof, len(top)), dtype=complex)
    expanded[active, :] = vectors[:, top]
    mismatch = interaction_action(band, material, beta, expanded) - expanded * values[top]
    residuals = np.linalg.norm(mismatch, axis=0)
    backward = residuals / (np.maximum(1., abs(values[top])) * np.linalg.norm(expanded, axis=0))
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(backward)) or max(backward) > 5e-11:
        raise ArithmeticError("Support eigenvectors failed the full-grid residual check")
    return float(abs(values[top[0]])), float(residuals[0]), float(max(backward))


def unresolved_beta(row):
    values = [row["rho_x_gv"], *row["rho_shifted"]]
    converged = [row["rho_solver_converged"], *row["rho_shifted_converged"]]
    return [k for k, (value, flag) in enumerate(zip(values, converged, strict=True)) if value is None or not flag]


def repair_spectrum(row, band, x):
    missing = unresolved_beta(row)
    if not missing:
        return row
    if row["dof"] != band.dof or not np.isclose(row["frequency_ghz"], band.frequency, rtol=0., atol=1e-13):
        raise ValueError("The exact-support spectral solve must use the saved diagnostic mesh and frequency")
    start = perf_counter()
    cells, active, green = support_green(band, x)
    entries = []
    new = {**row, "rho_shifted": row["rho_shifted"].copy(),
           "rho_shifted_residuals": row["rho_shifted_residuals"].copy(),
           "rho_shifted_converged": row["rho_shifted_converged"].copy()}
    for k in missing:
        beta = ([0.] + list(row["beta"]))[k]
        rho, absolute, checked = support_spectrum(band, x, beta, cells, active, green)
        original = ({"radius": row["rho_x_gv"], "residual": row["rho_ritz_residual"],
                     "converged": row["rho_solver_converged"]} if k == 0 else
                    {"radius": row["rho_shifted"][k-1], "residual": row["rho_shifted_residuals"][k-1],
                     "converged": row["rho_shifted_converged"][k-1]})
        entries.append({"beta": beta, "previous_iterative": original, "full_grid_residual": absolute,
                        "max_scaled_full_grid_residual_leading_four": checked})
        if k == 0:
            new.update(rho_x_gv=rho, rho_ritz_residual=absolute, rho_solver_converged=True)
        else:
            new["rho_shifted"][k-1] = rho
            new["rho_shifted_residuals"][k-1] = absolute
            new["rho_shifted_converged"][k-1] = True
    new["spectral_fallback"] = {"solver": "dense eigendecomposition on exact nonzero material support",
                                "active_cells": int(cells.sum()), "active_dof": len(active), "fits": entries,
                                "wall_s": perf_counter() - start}
    return new


def projected_accuracy(band, current, resolved, modes, rank):
    basis = np.column_stack((resolved, modes[:, :rank]))
    left, sigma, _ = svd(basis, full_matrices=False, check_finite=False)
    orthogonal = left[:, sigma > 1e-9 * sigma[0]]
    left_out = current - orthogonal @ (orthogonal.conj().T @ current)
    return {"rank": orthogonal.shape[1], "current_l2_left_out": float(np.linalg.norm(left_out)/np.linalg.norm(current)),
            "relative_admittance_left_out": float(np.linalg.norm(band.rx @ left_out) / np.linalg.norm(band.rx @ current))}


def one_band(case, band):
    start = perf_counter()
    physical, x = te_contrast(band, case) if band.components == 2 else pec_contrast(band, case)
    current, residual, count = current_reference(band, physical, x)
    born = band.spatial_write(x @ band.spatial_read(band.drive))
    second = born + band.spatial_write(x @ band.spatial_read(band.apply_green(born)))
    exact = band.rx @ current
    born_error = np.linalg.norm(exact - band.rx @ born) / np.linalg.norm(exact)
    second_error = np.linalg.norm(exact - band.rx @ second) / np.linalg.norm(exact)
    _, _, visible = receiver_split(band.rx)
    svd_modes, _ = one_sided_rsvd(band, SPLIT_RANKS[-1], Clock(np.inf))
    fft_modes = fourier_basis(band, SPLIT_RANKS[-1])
    rho0, residual0, found0 = spectral_radius(band, x, 0.)
    shifted = [spectral_radius(band, x, beta) for beta in BETAS]
    return {"mother": case, "domain": "TE" if band.components == 2 else "3D",
            "frequency_ghz": band.frequency, "dof": band.dof, "rho_x_gv": rho0,
            "rho_ritz_residual": residual0, "rho_solver_converged": found0,
            "rho_shifted": [item[0] for item in shifted], "rho_shifted_residuals": [item[1] for item in shifted],
            "rho_shifted_converged": [item[2] for item in shifted], "beta": BETAS,
            "born_relative_delta_u_gap": float(born_error), "second_order_relative_delta_u_gap": float(second_error),
            "state_residual": residual, "krylov_iterations": count,
            "projected_current": {method: [projected_accuracy(band, current, visible, basis, rank)
                                           for rank in SPLIT_RANKS]
                                  for method, basis in (("tsom", svd_modes), ("fft_tsom", fft_modes))},
            "wall_s": perf_counter() - start}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=TE_CASES + VECTOR_CASES)
    parser.add_argument("--te-grid", type=int, default=64)
    parser.add_argument("--pec-grid", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rf-directory", type=Path)
    parser.add_argument("--resume-te-spectrum", action="store_true",
                        help="Fill unresolved spectra in existing TE records without recalculating their other metrics")
    args = parser.parse_args()
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot

    reserve_mac_memory_slot("Paper 1 current-space diagnostic")
    with threadpool_limits(limits=1):
        args.out.mkdir(parents=True, exist_ok=True)
        rows = []
        for case in args.cases:
            record = args.out / f"{case}.json"
            if record.exists():
                cases = json.loads(record.read_text())
                if args.resume_te_spectrum and case in TE_CASES and any(unresolved_beta(row) for row in cases):
                    obs = load_observation(case, "R2", "native_five", directory=args.rf_directory)
                    bands = make_bands(case, obs.z_background, args.te_grid, args.pec_grid)
                    for k, (row, band) in enumerate(zip(cases, bands, strict=True)):
                        if unresolved_beta(row):
                            _, x = te_contrast(band, case)
                            cases[k] = repair_spectrum(row, band, x)
                    temporary = record.with_suffix(".partial.json")
                    temporary.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
                    temporary.replace(record)
                    print(case, "spectral radii", [r["rho_x_gv"] for r in cases], flush=True)
                rows.extend(cases)
                continue
            if args.resume_te_spectrum:
                raise FileNotFoundError(f"Replay the full diagnostic first: {record}")
            obs = load_observation(case, "R2", "native_five", directory=args.rf_directory)
            rig = None if case.startswith("TEWB") else load_3d_metadata(case)
            bands = make_bands(case, obs.z_background, args.te_grid, args.pec_grid, rig)
            cases = [one_band(case, band) for band in bands]
            record.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
            rows.extend(cases)
            print(case, "spectral radii", [r["rho_x_gv"] for r in cases], flush=True)
        if args.resume_te_spectrum:
            # Resuming a subset must keep the compact table for every saved case.
            saved_files = [args.out / f"{case}.json" for case in TE_CASES + VECTOR_CASES]
            rows = [row for file in saved_files if file.is_file() for row in json.loads(file.read_text())]
        compact = [{"mother": r["mother"], "domain": r["domain"], "frequency_ghz": r["frequency_ghz"],
                    "rho_x_gv": r["rho_x_gv"], "rho_solver_converged": r["rho_solver_converged"],
                    "rho_beta_0p8": r["rho_shifted"][0], "rho_beta_0p4": r["rho_shifted"][1],
                    "rho_beta_0p2": r["rho_shifted"][2], "born_relative_delta_u_gap": r["born_relative_delta_u_gap"],
                    "tsom_128_current_error": r["projected_current"]["tsom"][-1]["current_l2_left_out"],
                    "tsom_128_port_error": r["projected_current"]["tsom"][-1]["relative_admittance_left_out"],
                    "fft_128_current_error": r["projected_current"]["fft_tsom"][-1]["current_l2_left_out"],
                    "fft_128_port_error": r["projected_current"]["fft_tsom"][-1]["relative_admittance_left_out"]}
                   for r in rows]
        if compact:
            table = args.out / "internal_current.csv"
            temporary = table.with_suffix(".partial.csv")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, list(compact[0]))
                writer.writeheader()
                writer.writerows(compact)
            temporary.replace(table)


if __name__ == "__main__":
    main()
