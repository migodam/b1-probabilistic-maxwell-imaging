"""Closed-shell five-band paired replay with train-only Stage 1.

Online inference receives train ports and public instrument/model settings.
Fine-grid archived truth and all-port observations are reserved for replay/scoring.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

for variable in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, generate_binary_structure, label

HERE = Path(__file__).resolve().parent
LD26_SOURCE_PATH = Path("research/multifrequency_loss_dispersion_20261202")
PROJECT = next(root for root in (HERE, *HERE.parents)
               if (root / LD26_SOURCE_PATH / "design.py").is_file())
LD26_SOURCE = PROJECT / LD26_SOURCE_PATH
LD26_ARCHIVE = PROJECT / ".artifacts/multifrequency_loss_dispersion_20261202/observations"
sys.path.insert(0, str(LD26_SOURCE))

from design import (AMPLITUDE, FINE_H, FREQ, H, HELD_R, HELD_S, IMAGE_SHAPE,
                    ROI, SCALE_X, TRAIN_R, TRAIN_S, ImageBasis, make_waves,
                    material_columns)
from invert import Problem, fit
from roi_wave import WindowWave

BANDS = np.array([0, 1, 2, 4, 5])
NOISE_FRACTION = .10
HOST_SCALES = np.array([.85, 1.15, .70, 1.30])
FIT_BUDGET = 12
LAW = "nondisp"


def clock():
    return perf_counter(), process_time()


def elapsed(start):
    return {"wall_s": perf_counter() - start[0], "cpu_s": process_time() - start[1]}


def rms(values):
    return float(np.sqrt(np.mean(np.abs(values)**2)))


def source_digest(path):
    return {"path": str(path.relative_to(PROJECT)), "sha256": sha256(path.read_bytes()).hexdigest()}


def host_partition(basis, real_coef):
    """Use the established coarse-image high-contrast detector and its halo."""
    image = gaussian_filter(real_coef.reshape(IMAGE_SHAPE), .75, mode="nearest")
    threshold = max(.85, .55 * np.percentile(image, 98))
    regions, _ = label(image >= threshold, generate_binary_structure(2, 2))
    kept = np.flatnonzero(np.bincount(regions.ravel())[1:] >= 5) + 1
    mask = binary_dilation(np.isin(regions, kept), structure=generate_binary_structure(2, 1))
    valid = bool(.008 <= mask.mean() <= .45)
    nodes = (basis.basis @ mask.ravel().astype(float) >= .5) & valid
    return nodes, {"threshold": float(threshold), "valid": valid,
                   "coefficient_host_fraction": float(mask.mean()),
                   "node_host_fraction": float(nodes.mean())}


def stage_one(windows, basis, y_train, sigma):
    """Fit the existing passive joint flat DBIM from air on public pixels."""
    if y_train.shape != (len(BANDS), len(TRAIN_R), len(TRAIN_S)):
        raise ValueError("Stage 1 accepts only the frozen five-band train block")
    # The shared solver indexes the public train block from an all-port carrier.
    # The carrier is built exclusively from legal inputs. Its other entries are zero.
    carrier = np.zeros((len(FREQ), 24, 12), complex)
    carrier[np.ix_(BANDS, TRAIN_R, TRAIN_S)] = y_train
    problem = Problem(windows, basis, BANDS, carrier, LAW, sigma / NOISE_FRACTION)
    coeff, fit_record = fit(problem, np.zeros(len(SCALE_X[LAW]) * basis.ncoef), FIT_BUDGET)
    coeff = coeff.reshape(len(SCALE_X[LAW]), -1)
    mask, partition = host_partition(basis, SCALE_X[LAW][0] * coeff[0])
    fit_chi, blind_chi, blind_u, blind_port, fit_port = [], [], [], [], []
    for idx in BANDS:
        op = windows[idx]
        q = basis.to_nodes(material_columns(FREQ[idx], LAW) @ coeff)
        q_host = q.copy()
        q_host[basis.ids[~mask]] = 0
        d, u, _ = op.solve(q_host)
        fit_port.append(AMPLITUDE * op.solve(q)[0])
        fit_chi.append(q[basis.ids])
        blind_chi.append(q_host[basis.ids])
        blind_port.append(AMPLITUDE * d)
        blind_u.append(AMPLITUDE * u)
    fit_record["train_full_fit_residual_complex_rms"] = rms(
        np.asarray(fit_port)[:, TRAIN_R][:, :, TRAIN_S] - y_train
    )
    fit_record["train_host_only_residual_complex_rms"] = rms(
        np.asarray(blind_port)[:, TRAIN_R][:, :, TRAIN_S] - y_train
    )
    return (
        dict(blind_port=np.asarray(blind_port), blind_u=np.asarray(blind_u),
             blind_host_weight=mask.astype(float), blind_roi_weight=(~mask).astype(float),
             fit_chi=np.asarray(fit_chi)[0], blind_chi=np.asarray(blind_chi)[0],
             fit_chi_by_frequency=np.asarray(fit_chi), fit_port=np.asarray(fit_port)),
        np.asarray(blind_chi), {"fit": fit_record, "partition": partition},
    )


def exact_host_mismatch(ops, host_chi, base_port, embed):
    """Four original-frequency nonlinear rerenders of a fixed host support."""
    return np.asarray([
        base_port - AMPLITUDE * np.asarray([
            wave.solve(embed(i, factor * contrast))[0]
            for i, (wave, contrast) in enumerate(zip(ops, host_chi, strict=True))
        ])
        for factor in HOST_SCALES
    ])


def prepare_truth(key, geometry, path, waves, slab):
    with np.load(path, allow_pickle=False) as archived:
        np.testing.assert_array_equal(archived["f_ghz"][BANDS], FREQ[BANDS])
        positive_port = archived["clean"][BANDS]
        positive_native = archived["observed"][BANDS]
        archive_noise = archived["noise"][BANDS]
        region_chi = archived["region_q"][BANDS]
    weights = geometry["frac_fine"]
    host_chi = region_chi[:, [0]] * weights[0]
    positive_chi = region_chi @ weights
    oracle_u, true_u, host_port = [], [], []
    for band, (wave, host, positive) in enumerate(zip(waves, host_chi, positive_chi, strict=True)):
        np.testing.assert_array_equal(wave.xy, geometry["xy_fine"])
        d, u, _ = wave.solve(positive)
        np.testing.assert_allclose(AMPLITUDE * d, positive_port[band], rtol=1e-9, atol=1e-11)
        true_u.append(AMPLITUDE * u[slab])
        d, u, _ = wave.solve(host)
        host_port.append(AMPLITUDE * d)
        oracle_u.append(AMPLITUDE * u[slab])
        print(f"{key} fine parent and exact core removal {FREQ[BANDS[band]]:.2f} GHz",
              flush=True)
    host_port = np.asarray(host_port)
    np.testing.assert_allclose(positive_native - positive_port, archive_noise, rtol=2e-11, atol=1e-13)
    direction = geometry["noise_unit"][BANDS]
    direction_train_rms = rms(direction[:, TRAIN_R][:, :, TRAIN_S])
    positive_train_rms = rms(positive_port[:, TRAIN_R][:, :, TRAIN_S])
    sigma = NOISE_FRACTION * positive_train_rms
    shared_noise = direction * (sigma / direction_train_rms)
    np.testing.assert_allclose(rms(shared_noise[:, TRAIN_R][:, :, TRAIN_S]), sigma)
    oracle_mismatch = exact_host_mismatch(waves, host_chi, host_port, lambda _, q: q)
    return {
        "positive_port": positive_port, "host_port": host_port,
        "delta_port": positive_port - host_port,
        "true_u": np.asarray(true_u), "oracle_u": np.asarray(oracle_u),
        "oracle_mismatch": oracle_mismatch, "host_weight": weights[0, slab],
        "weak_weight": weights[1, slab], "sigma": np.asarray(sigma),
        "shared_noise": shared_noise, "native_noise": archive_noise,
        "positive_y_native": positive_native,
        "positive_chi": positive_chi[:, slab], "host_chi": host_chi[:, slab],
        "frequencies": FREQ[BANDS], "host_scales": HOST_SCALES,
        "fine_x": waves[0].xy[slab, 0], "fine_y": waves[0].xy[slab, 1],
        "train_rx": TRAIN_R, "train_tx": TRAIN_S, "held_rx": HELD_R, "held_tx": HELD_S,
    }, {"parent_positive_train_rms": positive_train_rms,
        "replay_noise_train_complex_rms": sigma,
        "archive_noise_train_complex_rms": rms(archive_noise[:, TRAIN_R][:, :, TRAIN_S]),
        "noise_is_rescaled_stored_direction": True}


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def write_online(directory, name, result, y_train, sigma, fit_valid):
    """Save the complete allowed interface for online scoring setup."""
    temp = directory / f"{name}.tmp.npz"
    np.savez_compressed(
        temp, Y_train=y_train, sigma=sigma, fit_valid=fit_valid,
        K_host_train=result["blind_port"][:, TRAIN_R][:, :, TRAIN_S],
        blind_u_train=result["blind_u"][:, :, TRAIN_S],
        blind_host_weight=result["blind_host_weight"],
        blind_roi_weight=result["blind_roi_weight"],
    )
    temp.replace(directory / f"{name}.npz")


def main(output):
    wall_start = clock()
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    online = output / "online"
    online.mkdir(parents=True, exist_ok=True)
    geometry_path = LD26_ARCHIVE / "closed_shell_geometry.npz"
    with np.load(geometry_path, allow_pickle=False) as archive:
        geometry = dict(archive)
    np.testing.assert_array_equal(geometry["train_s"], TRAIN_S)
    np.testing.assert_array_equal(geometry["train_r"], TRAIN_R)
    np.testing.assert_array_equal(geometry["held_s"], HELD_S)
    np.testing.assert_array_equal(geometry["held_r"], HELD_R)

    start = clock()
    coarse = make_waves(frequencies=FREQ[BANDS])
    basis = ImageBasis(coarse[0])
    windows = dict(zip(BANDS, (WindowWave(w, basis.ids) for w in coarse), strict=True))
    cost = {"coarse_shared_setup": elapsed(start), "pairs": {}, "observations": {}}

    def embed(_, contrast):
        q = np.zeros(basis.n, complex)
        q[basis.ids] = contrast
        return q

    start = clock()
    fine = make_waves(step=FINE_H, frequencies=FREQ[BANDS])
    slab = ImageBasis(fine[0]).ids
    cost["fine_shared_setup"] = elapsed(start)
    metadata = {
        "frequencies_ghz": FREQ[BANDS].tolist(), "archive_band_indices_zero_based": BANDS.tolist(),
        "fine_step_m": FINE_H, "inverse_step_m": H, "inverse_extent_m": ROI.tolist(),
        "coarse_image_shape": list(IMAGE_SHAPE), "amplitude_per_source": AMPLITUDE,
        "fit_budget_per_frequency": FIT_BUDGET, "fit_law": LAW, "fit_start": "air",
        "data_type": "synthetic 2D scalar TM plane-wave data",
        "source": source_digest(geometry_path), "pairs": {}, "observations": {},
        "noise_replay": "10% complex RMS relative to positive train ports within each regime; "
                        "the same rescaled archive direction is added to both members of each pair",
        "mismatch": "true host scattered ports minus ports after complex contrast scaling "
                    "by each listed host factor on the oracle or blind host model, "
                    "with support and source amplitudes fixed",
        "host_scales": HOST_SCALES.tolist(),
        "blind_roi": "full inverse slab complement of image-derived host",
        "field_units": "total complex field including the archive illumination amplitude",
        "independent_specimens": 1,
    }

    for key in ("A", "B_high"):
        parent = LD26_ARCHIVE / f"ld26_closed_shell__{key}__h50.npz"
        start = clock()
        truth, pair_metadata = prepare_truth(key, geometry, parent, fine, slab)
        cost["pairs"][key] = {"offline_fine_truth_with_mismatch": elapsed(start)}
        metadata["pairs"][key] = {"archived_parent": source_digest(parent), **pair_metadata}

        for is_null in (False, True):
            tag = "_null" if is_null else ""
            observation = f"ld26_shell_{key}{tag}_5f"
            y = (truth["host_port"] if is_null else truth["positive_port"]) + truth["shared_noise"]
            y_train = y[:, TRAIN_R][:, :, TRAIN_S].copy()
            start = clock()
            blind, blind_q, fit_record = stage_one(windows, basis, y_train, float(truth["sigma"]))
            timings = {"blind_online_fit_and_host_model": elapsed(start)}
            start = clock()
            write_online(online, observation, blind, y_train, truth["sigma"],
                         fit_record["partition"]["valid"])
            timings["online_array_serialization"] = elapsed(start)
            start = clock()
            blind_mismatch = exact_host_mismatch(
                [windows[i] for i in BANDS], blind_q, truth["host_port"], embed,
            )
            timings["offline_blind_host_mismatch"] = elapsed(start)
            start = clock()
            true_chi = truth["host_chi" if is_null else "positive_chi"][0]
            y_native = (truth["host_port"] + truth["native_noise"]
                        if is_null else truth["positive_y_native"])
            temp = raw / f"{observation}.tmp.npz"
            np.savez_compressed(
                temp, **truth, **blind, Y=y, Y_train=y_train, Y_native=y_native,
                blind_mismatch=blind_mismatch, true_chi=true_chi,
                blind_x=coarse[0].xy[basis.ids, 0], blind_y=coarse[0].xy[basis.ids, 1],
                fit_extent=ROI, fine_h=FINE_H, blind_h=H,
            )
            temp.replace(raw / f"{observation}.npz")
            timings["offline_array_serialization"] = elapsed(start)
            cost["observations"][observation] = timings
            metadata["observations"][observation] = {
                "kind": "exact core-removed control" if is_null else "archived positive with noise replay",
                "native_is_archived": not is_null, **fit_record,
            }
            print(f"wrote {observation} {fit_record['fit']['stop']}", flush=True)
            write_json(raw / "metadata_multiband.json", metadata)
            write_json(raw / "cost_multiband.json", cost)
    cost["all"] = elapsed(wall_start)
    write_json(raw / "cost_multiband.json", cost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    main(parser.parse_args().output)
