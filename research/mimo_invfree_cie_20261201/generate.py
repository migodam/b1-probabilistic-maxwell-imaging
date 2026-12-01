#!/usr/bin/env python3
"""Generate blind local MIMO observations on the independent 96² TM grid."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

for variable in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import scipy

from fine_forward import FineInterior, point_green
from materials_truth import CONFIRMATION, DEVELOPMENT, SHELL, material

FREQUENCY = 400e6
LIGHT_SPEED = 3e8
K0 = 2 * np.pi * FREQUENCY / LIGHT_SPEED
WIDTH = 2.0
FINE_SIDE = 96
COARSE_SIDE = 32
GAMMA_FEED = 0.035
FEED_COUPLING = np.sqrt(2 * GAMMA_FEED)
D_NOMINAL = -1j * (GAMMA_FEED + 0.025)
NOISE_LEVELS = (1, 3, 5, 10)
ARRAYS = (16, 24)
MASTER_COUNT = 48
PORT_RADIUS = 1.48
PROBE_RADIUS = 1.68
PROBE_COUNT = 8
DRIFT_SEED = 2026120101
RECEIVER_SEED = 2026120102
PROBE_SEED = 2026120103


def circle_points(radius, angle):
    return radius * np.column_stack((np.cos(angle), np.sin(angle)))


def geometry():
    array_ids = {count: np.arange(0, MASTER_COUNT, MASTER_COUNT // count) for count in ARRAYS}
    master_ids = np.unique(np.concatenate(list(array_ids.values())))
    master_points = circle_points(PORT_RADIUS, 2 * np.pi * (master_ids + 0.5) / MASTER_COUNT)
    probes = circle_points(PROBE_RADIUS, 2 * np.pi * (np.arange(PROBE_COUNT) + 0.375) / PROBE_COUNT)
    return array_ids, master_ids, master_points, probes


def proper_noise(seed, shape):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def random_d(material_index):
    rng = np.random.default_rng(np.random.SeedSequence([DRIFT_SEED, material_index]))
    reactance = rng.uniform(-0.20, 0.22, MASTER_COUNT)
    absorption = rng.uniform(0.01, 0.045, MASTER_COUNT)
    return reactance - 1j * (GAMMA_FEED + absorption)


def stress_d(g_oo):
    count = len(g_oo)
    scan = np.linspace(-0.20, 0.22, 841)
    scans = (scan[:, None, None] - 1j * GAMMA_FEED) * np.eye(count)
    minimum = np.linalg.svd(scans - g_oo, compute_uv=False)[:, -1]
    index = np.argmin(minimum)
    return np.full(count, scan[index] - 1j * GAMMA_FEED), scan, minimum


def response(d, g_oo, g_ho, material_oo, material_ho):
    """Read physical outgoing waves after exciting one unit-total launch sequence."""
    count = len(d)
    identity = np.eye(count, dtype=complex)
    a = 1 / np.sqrt(count)
    impedance = np.diag(d) - g_oo - material_oo
    k = np.linalg.solve(impedance, identity)
    s = identity + 1j * FEED_COUPLING**2 * k
    probe_transfer = g_ho + material_ho
    b_probe = 1j * FEED_COUPLING**2 * a * (probe_transfer @ k)
    impedance_svals = np.linalg.svd(impedance, compute_uv=False)
    return {
        "impedance": impedance,
        "impedance_svals": impedance_svals,
        "K": k,
        "S": s,
        "raw": a * s,
        "probe": b_probe,
        "probe_transfer": probe_transfer,
    }


def relative_norm(value, reference):
    return float(np.linalg.norm(value) / max(np.linalg.norm(reference), np.finfo(float).tiny))


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez_compressed(file, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def write_json(path, payload):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
        temporary = Path(file.name)
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def generate_observations(root, object_id, material_index, family, array_ids,
                          master_ids, master_points, probes, currents, drift):
    records = []
    all_d = random_d(material_index)
    for count, physical_ids in array_ids.items():
        slots = np.searchsorted(master_ids, physical_ids)
        output = master_points[slots]
        goo = point_green(K0, output, output, self_term=True)
        gho = point_green(K0, probes, output)
        moo = currents["material_port_interaction"][np.ix_(slots, slots)]
        mho = currents["material_probe_interaction"][:, slots]
        stress = drift == "empty_tuned"
        if stress:
            d, scan, minimum = stress_d(goo)
            write_npz(root / "audit" / f"stress_scan_r{count}.npz",
                      port_ids=physical_ids, reactance_scan=scan, empty_sigma_min=minimum)
        else:
            d = all_d[physical_ids]
        clean = response(d, goo, gho, moo, mho)
        empty = response(d, goo, gho, np.zeros_like(moo), np.zeros_like(mho))
        train_draw = proper_noise([RECEIVER_SEED, material_index, count, int(stress)], (count, count))
        probe_draw = proper_noise([PROBE_SEED, material_index, count, int(stress)], (len(probes), count))
        incident = 1 / np.sqrt(count)
        incident_ref = incident * np.eye(count)
        interaction = goo - np.diag(np.diag(goo))
        s_norm = float(np.linalg.norm(clean["S"], ord=2))
        symmetric_error = relative_norm(clean["K"] - clean["K"].T, clean["K"])
        if s_norm > 1 + 1e-9 or symmetric_error > 5e-10:
            raise RuntimeError(f"Forward passivity or reciprocity violation for {object_id}, r={count}")
        for percent in NOISE_LEVELS:
            noise_fraction = percent / 100
            raw_sigma = noise_fraction / count
            raw_noise = raw_sigma * train_draw
            probe_noise = raw_sigma * probe_draw
            raw_obs = clean["raw"] + raw_noise
            k_obs = (raw_obs / incident - np.eye(count)) / (1j * FEED_COUPLING**2)
            identifier = f"mimo_{object_id}__r{count}__n{percent:02d}__{drift}"
            file = f"{identifier}.npz"
            public_file = root / "public" / file
            write_npz(
                public_file, observation_id=identifier, object_id=object_id,
                frequency_hz=FREQUENCY, wavenumber=K0, domain_width=WIDTH,
                coarse_side=COARSE_SIDE, port_positions=output, port_ids=physical_ids,
                Goo=goo, d_nominal=np.full(count, D_NOMINAL),
                K_obs=k_obs, raw_obs=raw_obs, rx_coupling=np.full(count, FEED_COUPLING),
                incident_amplitude=incident, raw_sigma=raw_sigma, noise_fraction=noise_fraction,
            )
            write_npz(root / "oracle" / file, observation_id=identifier, d_true=d)
            write_npz(
                root / "heldout" / file, observation_id=identifier,
                probe_positions=probes, probe_ids=np.arange(len(probes)),
                probe_coupling=FEED_COUPLING, Gho=gho, raw_sigma=raw_sigma,
                raw_probe_clean=clean["probe"], raw_probe_obs=clean["probe"] + probe_noise,
                raw_probe_empty=empty["probe"], raw_probe_noise=probe_noise,
                probe_transfer_clean=clean["probe_transfer"], probe_transfer_empty=empty["probe_transfer"],
            )
            write_npz(
                root / "audit" / file, observation_id=identifier,
                K_clean=clean["K"], S_clean=clean["S"], raw_clean=clean["raw"],
                K_empty=empty["K"], S_empty=empty["S"], raw_empty=empty["raw"],
                raw_noise=raw_noise, standard_noise=train_draw, standard_probe_noise=probe_draw,
                impedance_clean=clean["impedance"], impedance_empty=empty["impedance"],
                impedance_svals_clean=clean["impedance_svals"], impedance_svals_empty=empty["impedance_svals"],
            )
            records.append({
                "observation_id": identifier, "object_id": object_id, "family": family,
                "array_size": count, "noise_percent": percent, "drift": drift,
                "public_sha256": sha256(public_file),
                "d_re_min": float(d.real.min()), "d_re_max": float(d.real.max()),
                "d_im_min": float(d.imag.min()), "d_im_max": float(d.imag.max()),
                "loaded_impedance_sigma_min": float(clean["impedance_svals"][-1]),
                "empty_impedance_sigma_min": float(empty["impedance_svals"][-1]),
                "loaded_impedance_condition": float(clean["impedance_svals"][0] / clean["impedance_svals"][-1]),
                "empty_impedance_condition": float(empty["impedance_svals"][0] / empty["impedance_svals"][-1]),
                "loaded_S_max_singular": s_norm,
                "K_clean_reciprocity_relative": symmetric_error,
                "mutual_to_self_and_d_operator_norm_ratio": float(
                    np.linalg.norm(interaction, ord=2) / max(abs(d - np.diag(goo)))
                ),
                "noise_relative_incident": relative_norm(raw_noise, incident_ref),
                "noise_relative_raw_total": relative_norm(raw_noise, clean["raw"]),
                "noise_relative_active_induced": relative_norm(raw_noise, clean["raw"] - incident_ref),
                "noise_relative_target_only": relative_norm(raw_noise, clean["raw"] - empty["raw"]),
                "probe_noise_relative_total": relative_norm(probe_noise, clean["probe"]),
                "probe_noise_relative_target_only": relative_norm(probe_noise, clean["probe"] - empty["probe"]),
            })
    return records


def verify_archive(workspace, object_id, coarse, family):
    if not object_id.startswith("s2d_"):
        return {"archived_coarse_check": "not applicable to SRAP"}
    source = workspace / "research/srap_cie_array_study_20261121/data/truth" / f"{object_id}__pw180_10x20.npz"
    if not source.is_file():
        return {"archived_coarse_check": "archive unavailable", "archived_truth": str(source)}
    with np.load(source, allow_pickle=False) as archive:
        maximum_error = float(np.max(abs(archive["m"] - coarse.ravel())))
        if maximum_error > 3e-14 or str(archive["family"]) != family:
            raise RuntimeError(f"SRAP analytic geometry diverges from archived truth for {object_id}")
    return {
        "archived_coarse_check": "passed", "archived_truth": str(source.relative_to(workspace)),
        "archived_truth_sha256": sha256(source), "archived_coarse_max_abs": maximum_error,
    }


def run(output, cohort):
    output.mkdir(parents=True, exist_ok=False)
    array_ids, master_ids, master_points, probes = geometry()
    model = FineInterior(FINE_SIDE, WIDTH, K0, master_points, probes)
    write_npz(
        output / "audit" / "fine_geometry.npz", fine_side=FINE_SIDE, fine_centers=model.centers,
        fine_cellwidth=model.cellwidth, domain_width=WIDTH, wavenumber=K0,
        fine_Gii_pair_kernel=model.kernel, port_ids=master_ids, port_positions=master_points,
        probe_positions=probes, fine_Gio=model.ports, fine_Gih=model.probes,
    )
    objects = DEVELOPMENT if cohort == "development" else CONFIRMATION
    records, material_records = [], []
    for object_id in objects:
        chi, material_index, family = material(object_id, model.centers)
        ratio = FINE_SIDE // COARSE_SIDE
        chi_coarse = chi.reshape(COARSE_SIDE, ratio, COARSE_SIDE, ratio).mean(axis=(1, 3))
        provenance = verify_archive(Path(__file__).resolve().parents[2], object_id, chi_coarse, family)
        currents = model.solve(chi)
        write_npz(
            output / "truth" / f"{object_id}.npz", object_id=object_id, family=family,
            chi_fine=chi.reshape(FINE_SIDE, FINE_SIDE), chi_coarse=chi_coarse,
            material_index=material_index, **currents,
        )
        drifts = ("random", "empty_tuned") if object_id == SHELL else ("random",)
        for drift in drifts:
            records.extend(generate_observations(
                output, object_id, material_index, family, array_ids,
                master_ids, master_points, probes, currents, drift,
            ))
        material_records.append({
            "object_id": object_id, "family": family, "material_index": material_index,
            "fine_solve_wall_s": currents["forward_wall_s"], "fine_solve_cpu_s": currents["forward_cpu_s"],
            "fine_solve_rhs_count": len(master_ids),
            "fine_solve_gmres_max_iterations": int(currents["gmres_iterations"].max()),
            "fine_solve_gmres_relres_max": float(currents["gmres_relative_residual"].max()),
            "fine_active_cell_count": len(currents["fine_active_indices"]),
            **provenance,
        })
        print(f"{object_id}: {len(records)} observation files, GMRES max residual "
              f"{currents['gmres_relative_residual'].max():.3g}, "
              f"fine solve {currents['forward_wall_s']:.2f}s", flush=True)
    primary_rows = [row for row in records if row["drift"] == "random" and row["noise_percent"] == 1]
    stress_qualification = {}
    for row in records:
        if row["drift"] != "empty_tuned" or row["noise_percent"] != 1:
            continue
        count = row["array_size"]
        primary = np.array([r["empty_impedance_sigma_min"] for r in primary_rows if r["array_size"] == count])
        relative = row["empty_impedance_sigma_min"] / float(np.median(primary))
        stress_qualification[str(count)] = {
            "empty_stress_sigma_min": row["empty_impedance_sigma_min"],
            "empty_primary_sigma_min_median": float(np.median(primary)),
            "ratio_to_median": relative,
            "qualifies_near_resonant_relative_to_regular_empty": relative <= 0.65,
        }
    receipt = {
        "cohort": cohort, "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "fine_setup_wall_s": model.setup_wall_s, "fine_setup_cpu_s": model.setup_cpu_s,
        "fine_side": FINE_SIDE, "coarse_side": COARSE_SIDE, "frequency_hz": FREQUENCY,
        "domain_width": WIDTH, "arrays": list(ARRAYS), "noise_levels_percent": list(NOISE_LEVELS),
        "material_records": material_records, "observations": records,
        "stress_qualification": stress_qualification,
    }
    write_json(output / "audit" / "generation_receipt.json", receipt)
    # Minimal public launch schedule, with no geometry labels, condition measures or truth.
    write_json(output / "public" / "observations.json", [{
        key: row[key] for key in ("observation_id", "object_id", "array_size", "noise_percent", "drift", "public_sha256")
    } for row in records])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=("development", "confirmation"))
    parser.add_argument("--output", required=True, type=Path, help="New empty output path")
    args = parser.parse_args()
    run(args.output, args.cohort)


if __name__ == "__main__":
    main()
