"""New circuit acquisitions from the sealed SRAP fine-grid Maxwell responses."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter, process_time

from common_dir5 import HERE, WORKSPACE, limit_threads, relerr, save_npz, write_json

limit_threads()

import numpy as np

MIMO = WORKSPACE / "research/mimo_invfree_cie_20261201"
sys.path.insert(0, str(MIMO))
from fine_forward import point_green
sys.path.pop(0)

R = 50.0
GAIN2 = 48.0
FEED_LOSS = 8.0
CONDUCTANCES = np.array([0.0, 1 / 50, 1 / 15])
NUM_PORTS = (8, 16, 24)
NOISE_LEVELS = (0, 1, 3)
ACQUISITIONS = {"one": [0], "two_50": [0, 1], "two_15": [0, 2], "three": [0, 1, 2]}
OBJECTS = tuple(f"s2d_{i:03d}" for i in range(5, 17))
SEED = 202612020580


def real_drift(ids, index):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
    drifts = rng.uniform(1, 17, 48) + 1j * rng.uniform(-40, 40, 48)
    return drifts[ids]


def nominal_impedance(k, positions, ids):
    g = point_green(k, positions, positions, self_term=True)
    return np.diag(FEED_LOSS + 2j * np.cos(ids)) - 1j * GAIN2 * g


def acquire(z, series, conductance, power_wave):
    """KCL, V=U+D I_m, U=Z I_a, and matched receiver at the outer plane."""
    n = len(z)
    ident = np.eye(n)
    inner = ident + conductance * z
    current_a = np.linalg.solve((series + R * ident) @ inner + z, 2 * np.sqrt(R) * power_wave)
    current_m = inner @ current_a
    node = z @ current_a
    voltage = node + series @ current_m
    reflected = (voltage - R * current_m) / (2 * np.sqrt(R))
    accepted = np.sum(abs(power_wave)**2 - abs(reflected)**2, axis=0)
    dissipated = (np.sum(np.real(current_a.conj() * node), axis=0)
                  + np.sum(np.real(current_m.conj() * (series @ current_m)), axis=0)
                  + conductance * np.sum(abs(node)**2, axis=0))
    checks = dict(incident_max_abs=float(abs((voltage + R * current_m) / (2*np.sqrt(R)) - power_wave).max()),
                  power_balance_max=float(abs(accepted - dissipated).max()))
    return reflected, current_a, checks


def draw_noise(index, count):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, index, count]))
    shape = (3, count, count)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def switch_witness(z, series):
    """Two passive decompositions of the same external exposed network."""
    n = len(z)
    ident = np.eye(n)
    change = np.diag(np.full(n, .5 + 6j))
    z_alt, series_alt = z + change, series - change
    power = ident / np.sqrt(n)
    b, _, _ = acquire(z, series, 0, power)
    b_alt, _, _ = acquire(z_alt, series_alt, 0, power)
    s, s_alt = b / power[0, 0], b_alt / power[0, 0]
    configs = [np.zeros_like(z), 0.47 * ident, -0.61j * ident,
               np.diag(np.exp(1j * np.linspace(0.1, 2.1, n))),
               .65 * np.roll(ident, 1, axis=0)]
    errors = []
    for gamma in configs:
        p1 = np.linalg.solve(ident - s @ gamma, s @ power)
        p2 = np.linalg.solve(ident - s_alt @ gamma, s_alt @ power)
        errors.append(relerr(p1, p2))
    first = acquire(z, series, 1 / R, power)[0]
    second = acquire(z_alt, series_alt, 1 / R, power)[0]
    return dict(external_relative_difference=max(errors), inner_shunt_relative_difference=relerr(first, second),
                hidden_z_delta_frob=float(np.linalg.norm(change)),
                alternate_z_min_dissipation=float(np.linalg.eigvalsh((z_alt + z_alt.conj().T) / 2).min()),
                alternate_series_min_dissipation=float(series_alt.diagonal().real.min()))


def material_data(out, archive, geom, object_id, index):
    with np.load(archive / "truth" / f"{object_id}.npz", allow_pickle=False) as source:
        port_feedback = source["material_port_interaction"]
        probe_feedback = source["material_probe_interaction"]
        true_m = source["chi_coarse"]
        fine_state_defect = float(source["gmres_relative_residual"].max())
        family = str(source["family"])
    k = float(geom["wavenumber"])
    records = []
    for count in NUM_PORTS:
        inner_started, inner_cpu = perf_counter(), process_time()
        ids = np.arange(0, 48, 48 // count)
        ix = np.searchsorted(geom["port_ids"], ids)
        if not np.array_equal(geom["port_ids"][ix], ids):
            raise RuntimeError("SRAP physical feed IDs do not match")
        positions = geom["port_positions"][ix]
        probes = geom["probe_positions"]
        z0 = nominal_impedance(k, positions, ids)
        z = z0 - 1j * GAIN2 * port_feedback[np.ix_(ix, ix)]
        d = np.diag(real_drift(ids, index))
        p0 = -1j * GAIN2 * point_green(k, probes, positions)
        p = p0 - 1j * GAIN2 * probe_feedback[:, ix]
        reciprocal_defect = relerr(z.T, z)
        dissipation = float(np.linalg.eigvalsh((z + z.conj().T) / 2).min())
        if reciprocal_defect > 2e-9 or dissipation < FEED_LOSS - 1e-8:
            raise RuntimeError(f"Physical antenna contract {object_id}, {count}: {reciprocal_defect=} {dissipation=}")
        unit = np.eye(count) / np.sqrt(count)
        clean, probe_current, audit = [], None, []
        for g in CONDUCTANCES:
            b, antenna_i, audit_this = acquire(z, d, g, unit)
            clean.append(b)
            audit.append(audit_this)
            if g == 0:
                probe_current = antenna_i
        raw_clean = np.stack(clean)
        probe_measured = p @ probe_current
        noise = draw_noise(index, count)
        case = f"dir5_rf_{object_id}__r{count:02d}"
        for percent in NOISE_LEVELS:
            key = f"{case}__n{percent:02d}"
            views = {}
            for name, slots in ACQUISITIONS.items():
                scale = 1 / np.sqrt(len(slots))
                raw = scale * raw_clean[slots] + percent / (100 * count) * noise[slots]
                views[f"{name}_power_waves"] = raw
            save_npz(out / "rf_inputs/public" / f"{key}.npz", observation=key, wave_noise_percent=percent,
                     side=32, domain_width=float(geom["domain_width"]), k=k, known_antenna_air=z0,
                     positions=positions, port_ids=ids, conductances=CONDUCTANCES, **views)
            records.append(dict(observation=key, object=object_id, array_ports=count, noise_percent=percent,
                                analysis_parent=case, public_file=f"rf_inputs/public/{key}.npz"))
        save_npz(out / "rf_inputs/offline" / f"{case}.npz", chi=true_m, antenna=z, series=d,
                 unshunted_antenna_currents=probe_current, z_air=z0, raw_clean=raw_clean,
                 probe_clean=probe_measured, probe_z=p, probe_air=p0, probe_positions=probes,
                 standard_receiver_noise=noise, fine_state_defect=fine_state_defect)
        save_npz(out / "rf_inputs/oracle" / f"{case}.npz", known_true_drift=d)
        checks = dict(parent=case, object=object_id, family=family, array_ports=count,
                      fine_state_defect=fine_state_defect, minimum_dissipation_ohm=dissipation,
                      reciprocal_defect=reciprocal_defect, wave_passivity_smax=float(max(
                          np.linalg.norm(state * np.sqrt(count), ord=2) for state in raw_clean)),
                      power_balance_max=max(row["power_balance_max"] for row in audit),
                      incident_max_abs=max(row["incident_max_abs"] for row in audit),
                      port_acquisition_wall=perf_counter() - inner_started,
                      port_acquisition_cpu=process_time() - inner_cpu, **switch_witness(z, d))
        yield records[-3:], checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--archive", type=Path, default=MIMO / "data")
    args = parser.parse_args()
    with np.load(args.archive / "audit/fine_geometry.npz", allow_pickle=False) as data:
        geometry = {key: data[key] for key in data.files}
    records, audit = [], []
    started = perf_counter()
    for index, object_id in enumerate(OBJECTS, start=5):
        for rec, checks in material_data(args.out, args.archive, geometry, object_id, index):
            records.extend(rec)
            audit.append(checks)
        print(object_id, len(records), flush=True)
    write_json(args.out / "RF_MANIFEST.json", dict(
        observation_units="one 400 MHz SRAP object and its paired antenna, load, and noise views",
        parent_archive=str(args.archive), conductance_S=CONDUCTANCES.tolist(),
        reference_ohms=R, max_clean_original_wave_error=max(a["incident_max_abs"] for a in audit),
        wall_s=perf_counter() - started, observations=records, physics=audit,
    ))


if __name__ == "__main__":
    main()
