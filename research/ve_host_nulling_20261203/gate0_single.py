"""Reopen the single-frequency archive and add one prespecified synthetic pair."""
import argparse
import json
from pathlib import Path
from dataclasses import replace
import sys
from time import perf_counter, process_time

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
TM = ROOT / "research/tm_scattering_pathology_20261202"
HD = ROOT / "research/host_decoupled_weak_target_20261202"
SOURCE = ROOT / ".artifacts/host_decoupled_weak_target_20261202/single/data"
sys.path[:0] = [str(TM), str(HD)]
from baselines import run_method
from fine import FineTM
from online import Settings, adaptive_host, load_reading
from physics import CoarseTM
from specimens import COARSE, FINE, K, WIDTH, acquisition, coarsen, disk

SCALES = (0.85, 1.15, 0.70, 1.30)
CASES = {
    "strong_weak": ("full", "half"),
    "closed_shell": ("full", "half"),
    "surrounded_columns": ("full",),
}
HOST_DISKS = (
    (-.70, .03, .27, 5.0),
    (.10, .70, .24, 4.2),
    (.68, .04, .26, 5.4),
    (-.04, -.67, .25, 4.7),
)
WEAK_DISK = (.05, -.02, .18, .4)


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def measured_paths(case, aperture):
    return [f"{case}{suffix}__{aperture}" for suffix in ("", "_null")]


def ensure_new_readings(out, fine, truth_pair, positive_port, host_port, sources, receivers):
    train_rx, train_tx = np.arange(32), np.arange(16)
    index = np.ix_(train_rx, train_tx)
    rng = np.random.default_rng(2026120304)
    unit = ((rng.normal(size=(32, 16)) + 1j * rng.normal(size=(32, 16))) / np.sqrt(2))
    sigma = .10 * np.sqrt(np.mean(abs(positive_port[index]) ** 2))
    for obs_id, port in zip(measured_paths("surrounded_columns", "full"),
                            (positive_port, host_port), strict=True):
        np.savez_compressed(out / "train" / f"{obs_id}.npz", Y=port[index] + sigma * unit,
                            tx_angles=sources[train_tx], rx_xy=receivers[train_rx],
                            n=COARSE, width=WIDTH, k=K, noise_sigma=sigma,
                            noise_relative=.10, observation_id=obs_id)
    host, weak = truth_pair
    np.savez_compressed(out / "raw/surrounded_columns_truth.npz", chi_fine=host + weak,
                        host_fine=host, host_weight=host > 0, weak_weight=weak > 0,
                        Y_clean=positive_port, Y_null=host_port, source_angles=sources,
                        receivers_xy=receivers, x=fine.centers[:, 0], y=fine.centers[:, 1],
                        standardized_noise_full=unit)


def offline_pair(case, fine, tx_angles, rx_xy, out):
    started_wall, started_cpu = perf_counter(), process_time()
    if case == "surrounded_columns":
        x, y = fine.centers.T
        host = sum(chi * disk(x, y, cx, cy, radius) for cx, cy, radius, chi in HOST_DISKS)
        cx, cy, radius, chi = WEAK_DISK
        weak = chi * disk(x, y, cx, cy, radius)
    else:
        archive = load(SOURCE / "private" / f"{case}.npz")
        np.testing.assert_array_equal(archive["source_angles"], tx_angles)
        np.testing.assert_array_equal(archive["receivers_xy"], rx_xy)
        material = archive["chi_fine"].ravel()
        host = np.where(archive["strong_fine"].ravel(), material, 0)
        weak = np.where(archive["feature_fine"].ravel(), material, 0)
        np.testing.assert_array_equal(host + weak, material)

    truth = fine.solve(host + weak)
    null = fine.solve(host)
    mismatches = []
    fine_solves = [truth, null]
    for scale in SCALES:
        shifted = fine.solve(scale * host)
        mismatches.append(null["Y"] - shifted["Y"])
        fine_solves.append(shifted)
    if case == "surrounded_columns":
        ensure_new_readings(out, fine, (host, weak), truth["Y"], null["Y"], tx_angles, rx_xy)
        positive_port, host_port = truth["Y"], null["Y"]
    else:
        np.testing.assert_allclose(truth["Y"], archive["Y_clean"], rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(null["Y"], archive["Y_null"], rtol=1e-9, atol=1e-10)
        positive_port, host_port = archive["Y_clean"], archive["Y_null"]

    return dict(
        positive_port=positive_port[None], host_port=host_port[None],
        true_u=truth["U"][None], oracle_u=null["U"][None],
        oracle_mismatch=np.stack(mismatches)[:, None], host_weight=host > 0,
        weak_weight=weak > 0, true_chi=host + weak, fine_x=fine.centers[:, 0],
        fine_y=fine.centers[:, 1], source_angles=tx_angles, receivers_xy=rx_xy,
    ), dict(
        elapsed_s=perf_counter() - started_wall, cpu_s=process_time() - started_cpu,
        fine_field_solves=len(fine_solves), fine_source_rhs=len(tx_angles) * len(fine_solves),
        gmres_iterations=sum(sum(item["gmres_iterations"]) for item in fine_solves),
        max_state_relative_residual=max(item["max_relative_residual"] for item in fine_solves),
    )


def online_fit(train_path, out):
    started_wall, started_cpu = perf_counter(), process_time()
    reading = load_reading(train_path)
    run = run_method(reading.model, reading.measured, "dbim", steps=8)
    fit = run["chi"][-1]
    settings = Settings()
    core, _, threshold, fraction, valid = adaptive_host(fit, reading.model.n, settings)
    first_fit_valid = valid
    cie_info = None
    chosen = "dbim_8"
    if not valid:
        cie = run_method(reading.model, reading.measured, "cie_soft", steps=24)
        cie_info = cie["info"]
        cie_fit = cie["chi"][-1]
        if np.percentile(cie_fit, 98) > 0:
            fit = cie_fit
            chosen = "soft_visible_cie_24"
            core, _, threshold, fraction, valid = adaptive_host(fit, reading.model.n, settings)
        if not valid and np.percentile(fit, 98) > 0:
            relative = replace(settings, host_threshold=0.)
            core, _, threshold, fraction, valid = adaptive_host(fit, reading.model.n, relative)
            chosen += "_relative_threshold"
    material = np.where(core, fit, 0.)
    pred, _, fields = reading.model.forward(material)
    if not valid:
        print(f"{reading.path.stem} invalid blind segmentation fraction {fraction}", flush=True)
    np.savez_compressed(
        out / "online" / f"{train_path.stem}.npz",
        blind_u_train=fields[None], blind_host_weight=core, blind_roi_weight=~core,
        blind_chi=material, fit_chi=fit, Y_train=reading.measured[None],
        K_host_train=pred[None], sigma=reading.noise_sigma, fit_valid=valid,
        blind_x=reading.model.centers[:, 0], blind_y=reading.model.centers[:, 1],
    )
    return dict(
        elapsed_s=perf_counter() - started_wall, cpu_s=process_time() - started_cpu,
        state_factorizations=reading.model.state_factorizations,
        state_rhs=reading.model.state_rhs, host_threshold=threshold, host_halo_fraction=fraction,
        masked_host_cells=int(core.sum()), fit_valid=valid, first_fit_valid=first_fit_valid,
        selected_stage1=chosen, cie_recovery_cost=cie_info, **run["info"],
    )


def bundle(train_path, out, pair, full_model, aperture, negative):
    start_wall, start_cpu = perf_counter(), process_time()
    blind = load(out / "online" / f"{train_path.stem}.npz")
    train_rx, train_tx = ((np.arange(32), np.arange(16)) if aperture == "full"
                          else (np.arange(16), np.arange(8)))
    train = np.ix_(np.arange(1), train_rx, train_tx)
    clean = pair["host_port"] if negative else pair["positive_port"]
    observed = clean.copy()
    observed[train] = blind["Y_train"]
    pred, _, fields = full_model.forward(blind["blind_chi"])
    np.testing.assert_allclose(pred[None][train], blind["K_host_train"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(fields[:, train_tx], blind["blind_u_train"][0],
                               rtol=1e-9, atol=1e-12)
    mismatch = np.stack([
        pair["host_port"] - full_model.forward(scale * blind["blind_chi"])[0][None]
        for scale in SCALES
    ])
    fit_unmasked_port = full_model.forward(blind["fit_chi"])[0][None]
    eq_error = np.linalg.norm(fields - full_model.incident
                              - full_model.G(blind["blind_chi"][:, None] * fields))
    np.savez_compressed(
        out / "raw" / f"{train_path.stem}.npz",
        **pair, **blind, Y=observed, blind_port=pred[None], blind_mismatch=mismatch,
        fit_unmasked_port=fit_unmasked_port, blind_u=fields[None],
        train_rx=train_rx, train_tx=train_tx, held_rx=np.arange(32, 48),
        held_tx=np.arange(16, 24), frequencies=np.array([1.]),
        negative=negative, source_archive=str(train_path.relative_to(ROOT)) if
        train_path.is_relative_to(ROOT) else str(train_path),
    )
    return dict(elapsed_s=perf_counter() - start_wall, cpu_s=process_time() - start_cpu,
                stage1_full_port_relative_state_residual=eq_error / np.linalg.norm(fields))


def run(out):
    started_wall, started_cpu = perf_counter(), process_time()
    for directory in ("raw", "train", "online"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    tx, rx = acquisition()
    fine = FineTM(FINE, WIDTH, K, tx, rx)
    full = CoarseTM(COARSE, WIDTH, K, tx, rx)
    cost = {"fine_shared_setup": {"elapsed_s": fine.setup_wall_s, "cpu_s": fine.setup_cpu_s},
            "offline_pairs": {}, "online_fits": {}, "offline_audits": {}}
    for case, apertures in CASES.items():
        pair, cost["offline_pairs"][case] = offline_pair(case, fine, tx, rx, out)
        base = out / "train" if case == "surrounded_columns" else SOURCE / "public"
        for aperture in apertures:
            for negative, obs_id in enumerate(measured_paths(case, aperture)):
                print(obs_id, flush=True)
                public = base / f"{obs_id}.npz"
                cost["online_fits"][obs_id] = online_fit(public, out)
                cost["offline_audits"][obs_id] = bundle(public, out, pair, full, aperture, negative)
    cost.update(elapsed_s=perf_counter() - started_wall, cpu_s=process_time() - started_cpu)
    save_json(out / "raw/cost_single.json", cost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
