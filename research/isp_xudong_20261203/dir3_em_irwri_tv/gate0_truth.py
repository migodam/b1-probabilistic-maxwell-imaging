"""Offline true-material cycle checks with self-generated and VIE data."""

import argparse
import json
from time import perf_counter, process_time

import numpy as np
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from gate1_run import DATA, HERE, Ports, _Timer, load
from irwri_pixel import MaterialTerm, TV_FRACTION, Wavefield, material_step
from pde_open import OpenHelmholtz


TESTS = (("tm01__d2p5__a360__n10", "2p5"),
         ("tm01__d2p5__a360__n10__dir3_lossless", "2p5"),
         ("austria_eps7_400MHz__full_fold", "400MHz"))
STEPS = 6


def relative(mismatch, reference):
    return float(np.linalg.norm(mismatch) / max(np.linalg.norm(reference), 1e-30))


def hpd_witness(model, truth, lam, mask, data, reference):
    """Factor the explicit sparse HPD normal system for one source column."""
    start, cpu = perf_counter(), process_time()
    matrix = model.system(truth)
    p = model.P[mask[:, 0]]
    measured = data[mask[:, 0], 0]
    normal = (matrix.conj().T @ matrix + lam * (p.conj().T @ p)).tocsc()
    assembled = perf_counter()
    factor = splu(normal)
    factored = perf_counter()
    source = model.mass @ (model.grid_material(truth) * model.incident[:, 0])
    rhs = matrix.conj().T @ source + lam * (p.conj().T @ measured)
    state = factor.solve(rhs)
    return dict(nodes=normal.shape[0], normal_nnz=normal.nnz, lu_nnz=factor.nnz,
                assembly_wall_s=assembled - start, factor_wall_s=factored - assembled,
                total_wall_s=perf_counter() - start, cpu_s=process_time() - cpu,
                backward=relative(normal @ state - rhs, rhs),
                state_vs_schur=relative(state - reference[:, 0], reference[:, 0]))


def audit(case, band, output, calibration):
    start, cpu = perf_counter(), process_time()
    filename = f"{case}--{band}.npz"
    arrays = load(DATA / "online" / filename)
    saved = load(DATA / "offline" / filename)
    truth = saved["material"].ravel()
    port = Ports(arrays)
    original_current, original_field, _, original_backward = port.forward(truth)
    native_ports = port.receive(original_current)
    options = {"source_calibration": calibration} if calibration else {}
    model = OpenHelmholtz(arrays, mode="huygens", refinement=1, **options)
    manufactured, pde_field, forward = model.forward(truth)
    manufactured = np.where(port.mask, manufactured, 0.0)
    field_locations = model.sample.T @ (model.incident + pde_field)
    sample_weight = np.asarray(model.sample.sum(axis=0)).ravel()
    field_locations = field_locations / np.maximum(sample_weight[:, None], 1e-30)
    source_scale = np.linalg.norm(model.A0 @ pde_field)
    timer = _Timer(240., perf_counter())
    seed = Wavefield(model, native_ports, port.mask)
    seed.update(np.zeros_like(truth), np.zeros_like(model.incident), timer)
    rows, saved_materials, best_schur = [], {}, None
    for name, data in (("pde_self", manufactured), ("independent_vie", native_ports)):
        for regularized in (False, True):
            track = Wavefield(model, data, port.mask)
            track.lambda_value = seed.lambda_value
            term = MaterialTerm(model)
            weight = 1.0 / (track.scale * track.lambda_value)
            dual = np.zeros_like(model.incident)
            material = truth.copy()
            air_bound = term.bind(model.incident, dual, weight)
            alpha = TV_FRACTION * float(np.median(air_bound[port.upper > 0])) * float(port.upper.max()) if regularized else 0.0
            trajectory = [material.copy()]
            for step in range(1, STEPS + 1):
                field, info = track.update(material, dual, timer)
                if name == "pde_self" and not regularized and step == 1:
                    best_schur = field.copy()
                target = model.A0 @ field - dual
                bound = term.bind(field + model.incident, target, weight)
                material, material_info = material_step(material, port.upper, port.shape, [term],
                                                        bound, alpha, timer)
                src = model.mass @ (model.grid_material(material)[:, None] * (field + model.incident))
                defect = model.A0 @ field - src
                dual -= defect
                current, _, _, native_backward = port.forward(material)
                prediction = port.receive(current)
                trajectory.append(material.copy())
                field_native = (model.sample.T @ (model.incident + field)) / np.maximum(
                    sample_weight[:, None], 1e-30)
                rows.append(dict(observation=name, tv=regularized, alpha=alpha, step=step,
                                 material_relative=relative(material - truth, truth),
                                 pde_relative_defect=relative(defect, src),
                                 dual_relative_on_true_source=float(np.linalg.norm(dual) / source_scale),
                                 dual_increment_on_true_source=float(np.linalg.norm(defect) / source_scale),
                                 pde_state_vs_true_pde=relative(field - pde_field, pde_field),
                                 total_field_vs_vie=relative(field_native - original_field, original_field),
                                 original_vie_port_vs_truth=relative(prediction - native_ports, native_ports),
                                 original_vie_backward=native_backward, **info, **material_info))
            key = name + ("_tv" if regularized else "_unregularized")
            saved_materials[key] = np.stack(trajectory)
            saved_materials[key + "_final_dual"] = dual.copy()
    explicit = hpd_witness(model, truth, seed.lambda_value, port.mask, manufactured, best_schur)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{case}.npz", truth=truth, pde_self_ports=manufactured,
                        original_vie_ports=native_ports, original_total=original_field,
                        baseline_pde_total_on_native=field_locations, **saved_materials)
    receipt = dict(case=case, band=band, frequency_wavenumber=float(arrays["k0"]),
                   observed_channels=int(port.mask.sum()), original_backward=original_backward,
                   pde_vie_port_at_true_material=relative(manufactured - native_ports, native_ports),
                   pde_vie_field_at_true_material=relative(field_locations - original_field, original_field),
                   pde_forward=forward, calibration=getattr(model, "calibration", None),
                   explicit_hpd=explicit, outer_steps=rows,
                   wall_s=perf_counter() - start, cpu_s=process_time() - cpu)
    (output / f"{case}.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(case, receipt["pde_vie_port_at_true_material"], explicit["factor_wall_s"],
          receipt["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--out", default=HERE / "gate0_truth", type=type(HERE))
    parser.add_argument("--source-calibration", choices=("frozen_air",))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        for case, band in TESTS:
            if args.case is None or case in args.case:
                audit(case, band, args.out, args.source_calibration)
