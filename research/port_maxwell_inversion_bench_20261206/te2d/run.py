"""Finite electric aperture loading and material inversion in 2D TE."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve, svdvals
from scipy.special import hankel1, j1

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "base_polarization_20261202"))
from coarse import Coarse
from materials import contrast
from te_operator import _dyadic

K = 2 * np.pi
SIDE = .52
APERTURE = .078
ZREF = 3.
PORT_ANGLES = np.array([.08, .78, 1.63, 2.42, 3.27, 4.04, 4.88, 5.66])
PORT_RADIUS = np.array([.44, .45, .438, .455, .44, .45, .457, .438])
PORT_DIRECTIONS = np.column_stack((np.cos(PORT_ANGLES), np.sin(PORT_ANGLES)))
PORTS = PORT_RADIUS[:, None] * PORT_DIRECTIONS
POL = PORT_DIRECTIONS[:, ::-1] * [-1., 1.]
N_PORTS = len(PORTS)
N_TRAIN = 6
TRAIN_R, TRAIN_T = np.triu_indices(N_TRAIN)
ALL_R, ALL_T = np.triu_indices(N_PORTS)
HELD = ALL_T >= N_TRAIN
HELD_R, HELD_T = ALL_R[HELD], ALL_T[HELD]
DROP = ~((TRAIN_R == 1) | (TRAIN_T == 1) | ((TRAIN_R == 3) & (TRAIN_T == 5)))
ARMS = ("point_no_feedback", "finite_no_feedback", "fixed", "schur")
LOADS = {"low": .12, "high": 8., "dropout": .12}
TRUTH = {"ellipse": (2.1, 4.1, 0., 0., 0., 0.),
         "shell": (4.7, 2.7, 0., 0., 0., 0.)}
N_INVERSE = 18
N_AUDIT, N_TRUTH = 44, 54
SEED = 20261206
NOISE = .01


def rel(error, reference):
    return float(np.linalg.norm(error) / max(np.linalg.norm(reference), 1e-30))


def disk_factor(radius):
    ka = K * radius
    return 2 * j1(ka) / ka


def dyadic_blocks(delta):
    xx, xy, yy = np.moveaxis(_dyadic(delta[..., 0], delta[..., 1], K), -1, 0)
    return np.stack((xx, xy, xy, yy), axis=-1).reshape(xx.shape + (2, 2))


def aperture_self():
    # Isotropic averaged dyadic from Tr(D)=k²g-delta. The difference of
    # two uniformly drawn disk points has density overlap(r)/(pi*a²)².
    nodes, weights = np.polynomial.legendre.leggauss(160)
    radius = APERTURE * (1 + nodes)
    u = radius / (2 * APERTURE)
    overlap = 2 * APERTURE**2 * (np.arccos(u) - u * np.sqrt(1 - u*u))
    area = np.pi * APERTURE**2
    radial_density = 2 * np.pi * radius * overlap / area**2
    green = np.dot(APERTURE * weights * radial_density, .25j * hankel1(0, K*radius))
    return (K*K*green - 1 / area) / 2


def empty_impedance():
    delta = PORTS[:, None] - PORTS[None, :]
    np.einsum("iik->ik", delta)[:] = [1., 0.]
    wave_coupling = disk_factor(APERTURE)**2 * np.einsum(
        "ri,rtij,tj->rt", POL, dyadic_blocks(delta), POL)
    np.fill_diagonal(wave_coupling, aperture_self())
    radiation = -1j * wave_coupling
    # Series reactance cancels the empty self reactance at this one frequency.
    tuner = -1j * np.diag(np.diag(radiation).imag)
    return radiation + tuner


def material_samples(name, x, y):
    inside = contrast(name, 4*x, 4*y) > 0
    mix_x = .5 + .5*np.tanh(x/.043)
    mix_y = .5 + .5*np.tanh(y/.071)
    inside, mix_x, mix_y = np.broadcast_arrays(inside, mix_x, mix_y)
    outside = ~inside
    basis = np.stack((inside*(1-mix_x), inside*mix_x,
                      outside*(1-mix_x)*(1-mix_y), outside*(1-mix_x)*mix_y,
                      outside*mix_x*(1-mix_y), outside*mix_x*mix_y), axis=-1)
    return basis, inside


def material_basis(name, n, sub=12):
    axis = ((np.arange(n * sub) + .5)/(n * sub) - .5) * SIDE
    basis, _ = material_samples(name, axis[None, :], axis[:, None])
    return basis.reshape(n, sub, n, sub, len(TRUTH[name])).mean(axis=(1, 3)).reshape(n*n, -1)


class Grid:
    def __init__(self, n):
        coarse = Coarse("TE", n, SIDE, K, [0], PORTS, POL, quadrature="disk")
        self.n = n
        self.area = coarse.h**2
        self.green = coarse._dense_green
        x, y = np.meshgrid(coarse.axis, coarse.axis)
        xy = np.column_stack((x.ravel(), y.ravel()))
        cell = disk_factor(coarse.h / np.sqrt(np.pi))
        self.point = cell * np.einsum(
            "ntij,tj->nit", dyadic_blocks(xy[:, None] - PORTS[None, :]), POL
        ).reshape(2*n*n, N_PORTS)
        self.finite = disk_factor(APERTURE) * self.point


def polarization_solve(green, source, x, count):
    matrix = np.empty_like(green, order="F")
    np.multiply(-x[:, None], green, out=matrix)
    matrix.ravel(order="F")[::len(matrix)+1] += 1
    factor = lu_factor(matrix, overwrite_a=True, check_finite=False)
    count["material_lu"] += 1
    count["material_rhs"] += source.shape[1]
    count["material_lu_full_order"] = len(matrix)
    return lu_solve(factor, x[:, None]*source, check_finite=False)


class Model:
    def __init__(self, green, b, area, empty, load, arm, width):
        self.arm = arm
        self.green = green
        self.b = b[:, :width]
        self.recv = -1j * area * b.T
        self.area = area
        self.empty = empty
        self.width = width
        self.h = ZREF * np.eye(N_PORTS) + empty + load*np.eye(N_PORTS)
        self.count = Counter()
        self.reuse_trial = False
        self.last_state = None
        self.hinv = self.port_inverse(self.h)
        if arm == "schur":
            correction = b @ (self.hinv @ self.recv)
            self.count["feedback_assembly_rank_width"] += b.shape[1]
            self.geff = green - correction
            self.source = b @ self.hinv[:, :width]
            self.readout = 2 * ZREF * self.hinv[:width] @ self.recv
        else:
            self.b = b

    def port_inverse(self, matrix):
        self.count["port_lu"] += 1
        self.count["port_rhs"] += N_PORTS
        return np.linalg.solve(matrix, np.eye(N_PORTS))

    def evaluate(self, x, basis=None):
        # Even during training, unmeasured/load-only ports remain active in
        # the small network. The measured wave indices alone enter the cost.
        width = self.width
        cached = self.reuse_trial and self.last_state is not None and np.array_equal(x, self.last_state[0])
        if cached:
            _, wave, current, target_inv = self.last_state
            self.count["cached_trial_state_hits"] += 1
        elif self.arm == "schur":
            current = polarization_solve(self.geff, self.source, x, self.count)
            wave = self.readout @ current
            target_inv = None
        else:
            current = polarization_solve(self.green, self.b, x, self.count)
            z = self.recv @ current
            if self.arm == "fixed":
                target_inv = self.port_inverse(self.h + z)
                wave = 2 * ZREF * (self.hinv - target_inv)
            else:
                target_inv = self.hinv
                wave = 2 * ZREF * self.hinv @ z @ self.hinv
            wave = wave[:width, :width]
        if self.reuse_trial:
            self.last_state = (x, wave, current, target_inv)
        jac = None
        if basis is not None:
            if self.arm == "schur":
                u = self.source + self.geff @ current
                self.count["G_effective_rhs"] += width
            else:
                e = self.b + self.green @ current
                self.count["G_rhs"] += e.shape[1]
                u = e @ target_inv[:, :width]
            self.count["jacobian_overlap_vectors"] += width * width
            jac = -2j * ZREF * self.area * np.einsum(
                "nj,nk,nm->jkm", u, u, basis, optimize=True)
        return wave, jac


def material_model(grid, basis, empty, load, arm, width=N_PORTS, active_only=False):
    active = np.repeat(np.any(basis[:, :2] > 0, axis=1), 2) if active_only else slice(None)
    b = (grid.point if arm == "point_no_feedback" else grid.finite)[active]
    green = grid.green[np.ix_(active, active)] if active_only else grid.green
    return Model(green, b, grid.area, empty, load, arm, width), np.repeat(basis, 2, axis=0)[active]


def physical_truth(grid, name, empty):
    basis = material_basis(name, grid.n)
    waves = {}
    for load_name in ("low", "high"):
        model, basis_vector = material_model(grid, basis, empty, LOADS[load_name], "fixed", active_only=True)
        waves[load_name] = model.evaluate(basis_vector @ TRUTH[name])[0]
    waves["dropout"] = waves["low"]
    return waves


def selection(matrix, mask):
    return matrix[TRAIN_R[mask], TRAIN_T[mask]]


def real_system(value):
    return np.concatenate((value.real, value.imag), axis=0)


def clock_stats(model, wall, cpu):
    return {"wall_s": perf_counter()-wall, "cpu_s": process_time()-cpu, **model.count}


def inverse(grid, basis, empty, load, arm, mask, observed, reuse_trial=False):
    wall, cpu = perf_counter(), process_time()
    model, basis_vector = material_model(grid, basis, empty, load, arm, width=N_TRAIN)
    model.reuse_trial = reuse_trial
    coef = np.array([1., 1., .05, .05, .05, .05])
    scale = np.linalg.norm(selection(observed, mask))
    y = selection(observed, mask)
    damping = 1e-3
    history = []
    last_value = np.inf
    stop = "accepted_iteration_cap"

    def state(current, jacobian):
        w, j = model.evaluate(basis_vector @ current, basis_vector if jacobian else None)
        r = real_system((selection(w, mask)-y)/scale)
        return r, real_system(selection(j, mask)/scale) if jacobian else None

    for iteration in range(19):
        residual, jac = state(coef, True)
        value = np.linalg.norm(residual)
        history.append({"coefficients": coef.copy().tolist(), "fit_relative_to_observed": float(value),
                        "damping": damping, **clock_stats(model, wall, cpu)})
        if abs(last_value-value) < 1e-9 or iteration == 18:
            stop = "training_decrease_tolerance" if iteration < 18 else stop
            break
        last_value = value
        jtj = jac.T @ jac
        diagonal = np.maximum(np.diag(jtj), .00001)
        gradient = jac.T @ residual
        for _ in range(12):
            step = np.linalg.solve(jtj + damping*np.diag(diagonal), -gradient)
            candidate = np.clip(coef+step, 0., 6.5)
            trial, _ = state(candidate, False)
            if np.linalg.norm(trial) < value:
                coef = candidate
                damping = max(damping*.4, 1e-7)
                break
            damping *= 4.
        else:
            stop = "no_training_improvement"
            break
    return coef, history, stop, clock_stats(model, wall, cpu)


def metrics(name, coeff, truth_coeff, n, sub=16):
    axis = ((np.arange(n*sub)+.5)/(n*sub)-.5)*SIDE
    x, y = axis[None, :], axis[:, None]
    bases, inside = material_samples(name, x, y)
    truth = bases @ truth_coeff
    reconstruct = (material_basis(name, n) @ coeff).reshape(n, n)
    reconstructed_step = reconstruct.repeat(sub, axis=0).repeat(sub, axis=1)
    error = reconstructed_step-truth
    return {"material_rel_l2": rel(error, truth),
            "inside_rel_l2": rel(error[inside], truth[inside]),
            "background_rms": float(np.sqrt(np.mean(error[~inside]**2))),
            "basis_continuous_rel_l2": rel(bases @ coeff - truth, truth)}


def audit(grid, name, empty, truth44, truth54):
    basis = material_basis(name, grid.n)
    direct, vectors = material_model(grid, basis, empty, LOADS["low"], "fixed")
    schur, _ = material_model(grid, basis, empty, LOADS["low"], "schur")
    cols = vectors @ np.asarray(TRUTH[name])
    direct_wave, direct_j = direct.evaluate(cols, vectors)
    schur_wave, schur_j = schur.evaluate(cols, vectors)
    direction = np.array([.6, -.27, .14, -.48, .07, .38])
    eps = 1e-5
    plus = schur.evaluate(cols + eps*(vectors @ direction))[0]
    minus = schur.evaluate(cols - eps*(vectors @ direction))[0]
    analytic = schur_j @ direction
    fit_j = real_system(selection(schur_j, np.ones(len(TRAIN_R), bool)))
    singular = svdvals(fit_j)
    checks = {"direct_schur_wave_rel": rel(direct_wave-schur_wave, schur_wave),
              "direct_schur_jac_rel": rel(direct_j-schur_j, schur_j),
              "schur_jac_centered_fd_rel": rel((plus-minus)/(2*eps)-analytic, analytic),
              "train_real_jac_singular_values": singular.tolist(),
              "empty_reciprocity_rel": rel(empty-empty.T, empty),
              "green_reciprocity_rel": rel(grid.green-grid.green.T, grid.green),
              "load": {}}
    for load_name in ("low", "high"):
        clean = truth54[load_name]
        model, _ = material_model(grid, basis, empty, LOADS[load_name], "fixed")
        diff44 = clean - truth44[load_name]
        matched = model.evaluate(cols)[0]
        checks["load"][load_name] = {
            "reference_44_to_54_rel": rel(diff44, clean),
            "reference_44_to_54_max_abs": float(np.max(np.abs(diff44))),
            "coarse_to_54_truth_rel": rel(matched-clean, clean),
            "truth_wave_reciprocity_rel": rel(clean-clean.T, clean),
            "truth_full_s_largest_singular_value": float(svdvals(np.eye(N_PORTS)-2*ZREF*model.hinv+clean)[0])
        }
    return checks


def plot_results(rows, traces, arrays, output, n):
    cases = list(TRUTH)
    fig, ax = plt.subplots(len(cases), len(ARMS)+1, figsize=(13, 5.8), constrained_layout=True)
    for i, case in enumerate(cases):
        for j, arm in enumerate(("truth", *ARMS)):
            image = arrays[f"{case}_truth_map" if arm == "truth" else f"{case}_low_{arm}_map"]
            artist = ax[i, j].imshow(image.reshape(n, n), vmin=0, vmax=5.,
                                     origin="lower", extent=(-SIDE/2, SIDE/2, -SIDE/2, SIDE/2))
            ax[i, j].set_title({"truth": "Truth (cell mean)", "point_no_feedback": "Point open loop",
                               "finite_no_feedback": "Finite open loop", "fixed": "Physical network",
                               "schur": "Exact Schur"}[arm])
            if arm != "truth":
                row=next(r for r in rows if (r["object"], r["scenario"], r["arm"])==(case, "low", arm))
                ax[i, j].set_xlabel(f"Material relative L2 = {row['material_rel_l2']:.3f}")
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            if j == 0:
                ax[i, j].set_ylabel(case.capitalize())
    fig.colorbar(artist, ax=ax, label="Permittivity contrast", shrink=.72)
    fig.savefig(output/"low_load_materials.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(12.5, 6.2), constrained_layout=True)
    labels = dict(zip(ARMS, ("Point open loop", "Finite open loop", "Physical network",
                            "Exact Schur"), strict=True))
    for i, case in enumerate(cases):
        for j, scenario in enumerate(LOADS):
            panel = ax[i, j]
            for arm in ARMS:
                states = traces[f"{case}/{scenario}/{arm}"]
                panel.plot([s["wall_s"] for s in states],
                           [100*s["physical_held_rel"] for s in states],
                           ".-", markersize=3, label=labels[arm])
            panel.axhline(5, color="0.6", linewidth=.8, linestyle="--")
            panel.axhline(2, color="0.8", linewidth=.8, linestyle="--")
            panel.set_yscale("log")
            panel.set_title(f"{case.capitalize()}, {scenario}")
            if i == len(cases)-1:
                panel.set_xlabel("Training wall time (s)")
            if j == 0:
                panel.set_ylabel("Physical held error (%)")
    ax[0, 0].legend(fontsize=8)
    fig.savefig(output/"held_accuracy_cost.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,
                        default=REPO/".artifacts/port_maxwell_inversion_bench_20261206/te2d")
    parser.add_argument("--inverse-grid", type=int, default=N_INVERSE)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    grid = Grid(args.inverse_grid)
    empty = empty_impedance()
    truth_audits, fine_truth = {}, {}
    # Keep only one high-resolution Green matrix resident at a time.
    for n, destination in ((N_AUDIT, truth_audits), (N_TRUTH, fine_truth)):
        fine = Grid(n)
        for name in TRUTH:
            destination[name] = physical_truth(fine, name, empty)
        del fine

    rng = np.random.default_rng(SEED)
    arrays = dict(port_positions=PORTS, port_polarizations=POL, empty_impedance=empty,
                  train_rows=TRAIN_R, train_columns=TRAIN_T, train_dropout_keep=DROP,
                  held_rows=HELD_R, held_columns=HELD_T)
    rows, traces, audits, interventions = [], {}, {}, []
    for name, coefficients in TRUTH.items():
        basis = material_basis(name, grid.n)
        arrays[f"{name}_truth_map"] = basis @ coefficients
        arrays[f"{name}_truth_coefficients"] = coefficients
        arrays[f"{name}_material_basis"] = basis
        clean_waves = fine_truth[name]
        basis_full = np.repeat(basis, 2, axis=0)
        audits[name] = audit(grid, name, empty, truth_audits[name], clean_waves)
        abs_noise = NOISE*np.linalg.norm(clean_waves["low"][ALL_R, ALL_T])/np.sqrt(len(ALL_R))
        independent = rng.normal(size=len(ALL_R))+1j*rng.normal(size=len(ALL_R))
        independent *= abs_noise*np.sqrt(len(ALL_R))/np.linalg.norm(independent)
        noise = np.zeros((N_PORTS, N_PORTS), complex)
        noise[ALL_R, ALL_T] = independent
        noise[ALL_T, ALL_R] = independent
        arrays[f"{name}_noise"] = noise
        audits[name]["abs_noise_rms"] = abs_noise
        for scenario, load in LOADS.items():
            mask = DROP if scenario == "dropout" else np.ones(len(TRAIN_R), bool)
            clean = clean_waves[scenario]
            observed = clean + noise
            obs_id = f"pmtebridge20261206_{name}_{scenario}_n54_disk8x8_t6_h2_noise01"
            arrays[f"{name}_{scenario}_clean"] = clean
            arrays[f"{name}_{scenario}_n44_clean"] = truth_audits[name][scenario]
            arrays[f"{name}_{scenario}_observed"] = observed
            physical, _ = material_model(grid, basis, empty, load, "schur")
            physical_high, _ = material_model(grid, basis, empty, LOADS["high"], "schur")
            for arm in ARMS:
                coef, path, stop, cost = inverse(grid, basis, empty, load, arm, mask, observed)
                native, _ = material_model(grid, basis, empty, load, arm)
                for step in path:
                    wave = physical.evaluate(basis_full @ step["coefficients"])[0]
                    step["physical_held_rel"] = rel((wave-clean)[HELD_R, HELD_T], clean[HELD_R, HELD_T])
                wave = physical.evaluate(basis_full @ coef)[0]
                wave_native = native.evaluate(basis_full @ coef)[0]
                arrays[f"{name}_{scenario}_{arm}_coef"] = coef
                arrays[f"{name}_{scenario}_{arm}_map"] = basis @ coef
                arrays[f"{name}_{scenario}_{arm}_physical"] = wave
                arrays[f"{name}_{scenario}_{arm}_native"] = wave_native
                row = dict(object=name, scenario=scenario, arm=arm, observation_id=obs_id, stop=stop,
                           train_pairs=int(mask.sum()), held_pairs=len(HELD_R),
                           fit_clean_relative_native=rel(selection(wave_native-clean, mask), selection(clean, mask)),
                           held_rel_native=rel((wave_native-clean)[HELD_R,HELD_T], clean[HELD_R,HELD_T]),
                           held_rel_physical=rel((wave-clean)[HELD_R,HELD_T], clean[HELD_R,HELD_T]),
                           held_rel_physical_noisy=rel((wave-observed)[HELD_R,HELD_T], clean[HELD_R,HELD_T]),
                           **metrics(name, coef, coefficients, grid.n), **cost)
                for threshold in (.05, .02):
                    at = next((step for step in path if step["physical_held_rel"] <= threshold), None)
                    for key in ("wall_s", "material_lu", "material_rhs"):
                        row[f"at_held_{int(100*threshold)}pct_{key}"] = at.get(key) if at is not None else None
                if scenario == "low":
                    intervention = physical_high.evaluate(basis_full @ coef)[0]
                    arrays[f"{name}_load_intervention_{arm}_physical"] = intervention
                    high = clean_waves["high"]
                    high_delta = high-clean
                    load_rel = rel(((intervention-wave)-high_delta)[HELD_R,HELD_T], high_delta[HELD_R,HELD_T])
                    direct_rel = rel((intervention-high)[HELD_R,HELD_T], high[HELD_R,HELD_T])
                    interventions.append(dict(object=name, arm=arm,
                                              held_causal_load_delta_rel=load_rel,
                                              held_high_load_rel=direct_rel))
                rows.append(row)
                traces[f"{name}/{scenario}/{arm}"] = path
                print(f"{name}/{scenario}/{arm} mat={row['material_rel_l2']:.4f} "
                      f"held={row['held_rel_physical']:.4f} {cost['wall_s']:.3f}s", flush=True)
    np.savez_compressed(out/"observations_and_reconstructions.npz", **arrays)
    for filename, data in (("scores", rows), ("load_intervention", interventions)):
        with (out/f"{filename}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
            writer.writeheader()
            writer.writerows(data)
    metadata = {"host": platform.node(), "platform": platform.platform(), "machine": platform.machine(),
                "thread_env": {i:os.environ[i] for i in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                "inverse_grid":grid.n,"truth_grid":N_TRUTH,"audited_truth_grid":N_AUDIT,
                "series_loads": LOADS, "aperture_radius_lambda": APERTURE, "reference_impedance": ZREF,
                "noise_rms_frac_of_low_target_diff": NOISE, "seed":SEED,
                "empty_impedance_minimum_hermitian_eigenvalue": float(np.linalg.eigvalsh(.5*(empty+empty.T.conj()))[0])}
    (out/"results.json").write_text(json.dumps(dict(metadata=metadata, audits=audits, scores=rows,
                                                    paths=traces, interventions=interventions), indent=2)+"\n")
    plot_results(rows, traces, arrays, out, grid.n)


if __name__ == "__main__":
    main()
