"""Time primal Jacobi CG and reciprocal Woodbury on the same physical tangents."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter, process_time
import os
import platform
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
PARENT = ROOT / ".artifacts/port_maxwell_prsom_material_subspace_20261209"
sys.path.insert(0, str(HERE.parent / "port_maxwell_prsom_material_subspace_20261209"))
from audit_dual import CASE, fixed_material, reciprocal_design, scalar_state
from campaign import center_observation, vector, write_arrays, write_json
from material_subspace import woodbury_direction
from backend_models import MaterialPrior, PECBand, TEBand, pec_grid, source_modules

METHODS = {"jacobi_1e-4": (1e-4, 320), "jacobi_1e-10": (1e-10, 1500),
           "woodbury": (None, None)}
DAMPING = (.012, 1e-5)
ORDERS = (np.arange(12), np.array([6, 0, 9, 3, 11, 1, 7, 4, 10, 2, 8, 5]))


@dataclass
class Tangent:
    identity: str
    field_side: int
    dimension: str
    material: np.ndarray
    low: np.ndarray
    high: np.ndarray
    design: np.ndarray
    residual: np.ndarray
    gradient: np.ndarray
    prior: sparse.csr_matrix
    common: dict


def voxel_tangent(side, observation, at):
    source = PARENT / "dual_audit" / f"pec_voxel_{side:02d}.npz"
    if source.is_file():
        with np.load(source, allow_pickle=False) as data:
            material = data["anchor"].ravel()
            if not np.array_equal(data["free"], np.arange(material.size)):
                raise ValueError("The parent table was restricted to a nontrivial free set")
            prior = sparse.csr_matrix((data["prior_data"], data["prior_indices"], data["prior_indptr"]),
                                      shape=(material.size,) * 2)
            return Tangent(f"voxel_{side:02d}", side, "3D per-voxel isotropic", material,
                           np.zeros_like(material), np.full_like(material, 7.), data["J"],
                           data["residual"], data["prior_gradient"], prior,
                           {"source": str(source.relative_to(ROOT)), "generated_this_round": False})
    stamp = perf_counter()
    fixture, models = pec_grid(side, float(at["gap"]), float(at["loss"]), float(at["reference"]),
                               bool(at["fixed_tuner"]), "T100", False, "pulse", "full")
    setup = perf_counter() - stamp
    material, _ = fixed_material(fixture)
    dispersion = 1. + 1j * models.LOSS_TANGENT / fixture.frequency
    stamp = perf_counter()
    dz, field, state_residual, state_iterations = scalar_state(fixture, material, dispersion)
    state = perf_counter() - stamp
    z = observation.z_background[0] + dz
    raw, _ = observation.predict_band(0, z)
    wave = observation.wave[0, 0]
    normalization = np.broadcast_to(observation.sigma[0].ravel()[0] * np.sqrt(wave.size), wave.shape)
    mismatch = (raw[0] - wave) / normalization
    stamp = perf_counter()
    design, _ = reciprocal_design(fixture, observation, z, field, dispersion, normalization)
    tangent = perf_counter() - stamp
    _, gradient, prior = MaterialPrior((side,) * 3, material.size, wave.size).evaluate(material, True)
    return Tangent(f"voxel_{side:02d}", side, "3D per-voxel isotropic", material,
                   np.zeros_like(material), np.full_like(material, models.MAX_ISO), design,
                   np.r_[mismatch.real, mismatch.imag], gradient, prior,
                   {"source": f"{CASE} archived R1 T100 waves, fixed pre-registered smooth anchor",
                    "generated_this_round": True, "setup_s": setup, "state_s": state, "tangent_s": tangent,
                    "state_residual": state_residual, "state_iterations": state_iterations})


def chart_tangent(case, side, anchor):
    stamp = perf_counter()
    observation = center_observation(case)
    if case.startswith("TEWB"):
        band = TEBand(side, float(observation.frequencies[0]), observation.z_background[0])
        dimension = "2D TE nodal"
    else:
        band = PECBand(side, "T100", observation.z_background[0], vector.load_3d_metadata(case))
        dimension = "3D PEC tensor chart"
    setup = perf_counter() - stamp
    objective = vector.Objective([band], observation, vector.Clock(120.))
    source = PARENT / "vector_online" / f"{case}__R1__known_rf_matched__full__dual.npz"
    if anchor == "parent_endpoint":
        with np.load(source, allow_pickle=False) as data:
            material = data["material"]
    else:
        material = np.zeros_like(band.low)
    stamp = perf_counter()
    result = objective.trial(material)
    state = perf_counter() - stamp
    stamp = perf_counter()
    design = objective.tangent(material, result)
    tangent = perf_counter() - stamp
    _, prior_gradient, prior = objective.prior.evaluate(material, True)
    residual = result[2]
    return Tangent(f"{case}_{side}_{anchor}", side, dimension, material, band.low, band.high, design,
                   np.r_[residual.real, residual.imag], prior_gradient, prior,
                   {"source": f"{case} archived R1 T100 waves",
                    "material_source": "zero" if anchor == "zero" else str(source.relative_to(ROOT)),
                    "setup_s": setup, "state_s": state, "tangent_s": tangent,
                    "state_residual": float(result[1][0][2]), "state_iterations": int(result[1][0][3])})


def packed_rows(port_ids):
    i, j = np.triu_indices(12)
    n = len(i)
    keep = np.isin(i, port_ids) & np.isin(j, port_ids)
    hits = np.flatnonzero(keep)
    return np.r_[hits, n + hits]


def relative_residual(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def clock_solve(name, system, rhs, design, residual, gradient, prior, shift, diagonal):
    started, cpu_started = perf_counter(), process_time()
    counts = {}
    if name == "woodbury":
        direction = woodbury_direction(design, residual, gradient, prior, shift, diagnostics=counts)
        iterations, info = 0, 0
    else:
        tolerance, maximum = METHODS[name]
        operator = LinearOperator((len(rhs), len(rhs)), matvec=system, dtype=float)
        m = LinearOperator(operator.shape, matvec=lambda v: v / (diagonal + shift), dtype=float)
        iterations = 0

        def count(_):
            nonlocal iterations
            iterations += 1

        direction, info = cg(operator, rhs, M=m, rtol=tolerance, atol=0., maxiter=maximum,
                             callback=count)
    duration, cpu = perf_counter() - started, process_time() - cpu_started
    action = system(direction)
    return direction, dict(wall_s=duration, cpu_s=cpu, cg_steps=iterations, cg_info=int(info),
                           residual=relative_residual(action, rhs),
                           quadratic_improvement=float(rhs @ direction - .5 * direction @ action), **counts)


def timed_case(problem, ports, order, damping, repeats, order_index):
    indices = packed_rows(ports)
    n_channels = len(indices) // 2
    scale = 78. / n_channels
    design = problem.design[indices] * np.sqrt(scale)
    residual = problem.residual[indices] * np.sqrt(scale)
    # The inherited 3-D TV and ridge are normalized by the number of complex channels.
    weight = scale if problem.dimension.startswith("3D") else 1.
    gradient_prior = problem.gradient * weight
    gradient = design.T @ residual + gradient_prior
    active = (((problem.material <= problem.low + 1e-11) & (gradient > 0.))
              | ((problem.material >= problem.high - 1e-11) & (gradient < 0.)))
    free = np.flatnonzero(~active)
    if not free.size:
        return None
    design = np.ascontiguousarray(design[:, free])
    grad_free = gradient_prior[free]
    prior = problem.prior[free][:, free] * weight
    diagonal = np.einsum("ij,ij->j", design, design) + prior.diagonal()
    shift = damping * np.maximum(diagonal, 1e-6)
    rhs = -gradient[free]

    def system(v):
        return design.T @ (design @ v) + prior @ v + shift * v

    samples, directions = {name: [] for name in METHODS}, {}
    names = tuple(METHODS)
    for rep in range(repeats):
        offset = (rep + order_index) % len(names)
        for name in names[offset:] + names[:offset]:
            direction, result = clock_solve(name, system, rhs, design, residual, grad_free,
                                            prior, shift, diagonal)
            samples[name].append(result)
            directions.setdefault(name, direction)
    reference = directions["woodbury"]
    relative_to_reference = {}
    for name, direction in directions.items():
        before, low, high = problem.material[free], problem.low[free], problem.high[free]
        limited_best = np.clip(before + reference, low, high) - before
        limited = np.clip(before + direction, low, high) - before
        relative_to_reference[name] = {
            "direction": relative_residual(direction, reference),
            "clipped_direction": relative_residual(limited, limited_best),
            "quadratic": relative_residual(samples[name][0]["quadratic_improvement"],
                                           samples["woodbury"][0]["quadratic_improvement"]),
        }
    return dict(tangent=problem.identity, field_side=problem.field_side, field_voxels=problem.field_side**3
                if problem.dimension.startswith("3D") else problem.field_side**2,
                representation=problem.dimension, material_coordinates=problem.material.size,
                free_coordinates=len(free), port_ids=ports.tolist(), port_order=order, complex_channels=n_channels,
                real_rows=2*n_channels, damping=damping, common=problem.common, measurements=samples,
                relative_to_woodbury=relative_to_reference)


def save_tangent(problem, out):
    write_arrays(out / "tangents" / f"{problem.identity}.npz", material=problem.material, low=problem.low,
                 high=problem.high, tangent=problem.design, residual=problem.residual, gradient=problem.gradient,
                 prior_data=problem.prior.data, prior_indices=problem.prior.indices, prior_indptr=problem.prior.indptr)


def bench(problem, out, ports, repeats):
    path = out / f"{problem.identity}.json"
    if path.is_file():
        packet = json.loads(path.read_text())
        if packet["ports"] != list(ports) or packet["repeats"] != repeats:
            raise ValueError(f"Timing parameters changed; use a new output directory: {path}")
        return packet
    records = []
    for damp_index, damping in enumerate(DAMPING):
        for k, count in enumerate(ports if damp_index == 0 else (4, 8, 12)):
            for order, ordering in enumerate(ORDERS if count in (4, 8) else ORDERS[:1]):
                row = timed_case(problem, ordering[:count], order, damping, repeats, k + damp_index)
                if row:
                    records.append(row)
    if problem.common.get("generated_this_round", True):
        save_tangent(problem, out)
    packet = {"repeats": repeats, "ports": list(ports), "records": records}
    write_json(path, packet)
    print(problem.identity, len(records), "matched fixed tangents", flush=True)
    return packet


def summarize(packets, out):
    rows = []
    for row in (row for packet in packets for row in packet["records"]):
        base = {k: v for k, v in row.items() if k not in ("common", "measurements", "relative_to_woodbury")}
        for method, results in row["measurements"].items():
            wall = [v["wall_s"] for v in results]
            dual = [v["wall_s"] for v in row["measurements"]["woodbury"]]
            paired = np.asarray(dual) / wall
            rows.append({**base, "method": method, "median_wall_s": np.median(wall),
                         "median_cpu_s": np.median([v["cpu_s"] for v in results]),
                         "cg_steps": results[0]["cg_steps"], "code": results[0]["cg_info"],
                         "max_normal_residual": max(v["residual"] for v in results),
                         "relative_direction_error": row["relative_to_woodbury"][method]["direction"],
                         "relative_clipped_error": row["relative_to_woodbury"][method]["clipped_direction"],
                         "relative_quadratic_error": row["relative_to_woodbury"][method]["quadratic"],
                         "woodbury_over_method": np.median(paired), "ratio_min": paired.min(),
                         "ratio_max": paired.max()})
    with (out / "crossover.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "metadata.json", {"host": platform.platform(), "cpu": platform.processor(),
               "threads": threadpool_info(), "clock": "actual wall and process CPU; timed normal solve only",
               "complex_channels": "independent upper-triangle pairs; there are twice as many real rows",
               "sector_controls": "two deterministic masks for 4 and 8 ports",
               "damping": list(DAMPING), "rows": len(rows)})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "crossover")
    parser.add_argument("--voxels", nargs="+", type=int, default=(4, 5, 6, 8, 10, 12, 14, 20, 24, 32))
    parser.add_argument("--ports", nargs="+", type=int, default=tuple(range(1, 13)))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot
    reserve_mac_memory_slot("Port–Maxwell tangent timing")
    with threadpool_limits(limits=1):
        observation = center_observation(CASE)
        at = vector.load_3d_metadata(CASE)
        packets = [bench(voxel_tangent(side, observation, at), args.out, args.ports, args.repeats)
                   for side in args.voxels]
        for case, side in (("TEWB01", 64), (CASE, 14), (CASE, 20)):
            for anchor in ("zero", "parent_endpoint"):
                packets.append(bench(chart_tangent(case, side, anchor), args.out, args.ports, args.repeats))
        summarize(packets, args.out)


if __name__ == "__main__":
    main()

