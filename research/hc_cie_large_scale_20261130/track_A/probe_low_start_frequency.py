"""Test a lower starting band with a matched repeat-measurement control."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from math import pi, sqrt
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as functional

from audit_frequency_phase import predict
from fh_cie import InversionBand, Settings, TorchRegularizer
from large_data import (
    DOMAIN_SIZE, ROI_RADIUS, ROOT_ENTROPY, _atomic_json, _atomic_npz, _fine_band, _json_ready,
    _unit_complex_noise, case_name, coords, load_offline, load_online, pixel_average, port_model,
    receiver_matrix, source_matrix,
)
from probe_midband_hop import replay_window
from replay_fixed_hop import plot_materials
from score_a import counts_of_run, relative, score_material


CASE = "large_development_0002__10l"
FINE_SIDE = 384
START_SIDE = 60
HIGH_SIDE = 160
LOW_ELECTRICAL = 1.
BASE_ELECTRICAL = 3.
WINDOW_SECONDS = 33.
NEW_NOISE_SEED = [ROOT_ENTROPY, 1060, 2, 10, 100]
SMOOTHING_LENGTH = sqrt(2*np.log(2))*DOMAIN_SIZE/(4*pi*LOW_ELECTRICAL)
ROUTES = {
    "original_3_to_3": ("base", "base"),
    "repeat_3_to_3": ("repeat", "base"),
    "low_1_to_3": ("low", "base"),
}


def acquisition(dataset, output, *, case_id=CASE):
    index = int(case_id.removeprefix("large_development_").removesuffix("__10l"))
    if case_name(index, 10, cohort="development") != case_id:
        raise ValueError("The supplemental observation must identify a 10λ development material")
    noise_seed = [*NEW_NOISE_SEED[:2], index, *NEW_NOISE_SEED[3:]]
    public_path = output/"START_BANDS_ONLINE.npz"
    private_path = output/"START_BANDS_OFFLINE.npz"
    proof_path = output/"ACQUISITION.json"
    if all(path.is_file() for path in (public_path, private_path, proof_path)):
        receipt = json.loads(proof_path.read_text(encoding="utf-8"))
        if receipt["case"] == case_id and receipt["fine_1_lambda"]["qualified"]:
            return
        raise ValueError("Existing acquisition does not match the frozen development case")
    scan = load_online(dataset, case_id, HIGH_SIDE, low_points_per_wavelength=20)
    truth = load_offline(dataset, case_id, FINE_SIDE)
    base = scan.low
    plan = dict(electrical=LOW_ELECTRICAL, master_tx=base.tx_index, master_rx=base.rx_index,
                holdout=truth.low.heldout_index, holdout_rx=base.rx_index)
    fields, proof = _fine_band(truth.material, FINE_SIDE, plan, device="cpu", method="helmholtz9",
                              backend="scipy", maxiter=320, restart=48, rhs_chunk=4,
                              reduce_to_support=True)
    if fields is None:
        _atomic_json(output/"ACQUISITION_FAILED.json", proof)
        raise RuntimeError("The 1λ fine forward solve did not qualify")
    port_indices = np.ix_(np.searchsorted(truth.low.master_rx_index, base.rx_index),
                          np.searchsorted(truth.low.master_tx_index, base.tx_index))
    train_clean = truth.low.clean[port_indices]
    held_clean, _ = truth.low.holdout_for(base.rx_index)
    if not np.array_equal(truth.low.noisy[port_indices], base.Y):
        raise ValueError("The saved 3λ data do not share the same training ports")
    if fields["clean"].shape != train_clean.shape or fields["heldout_master_clean"].shape != held_clean.shape:
        raise ValueError("The two first-window bands must have matching train and held dimensions")
    noise = np.random.default_rng(np.random.SeedSequence(noise_seed))
    train_noise = _unit_complex_noise(noise, train_clean.shape)
    held_noise = _unit_complex_noise(noise, held_clean.shape)
    ratio = scan.metadata["nominal_noise"]
    public = dict(case=np.asarray(case_id), tx_index=base.tx_index, rx_index=base.rx_index, mask=base.mask)
    offline = dict(case=np.asarray(case_id), held_tx=truth.low.heldout_index, rx_index=base.rx_index,
                   noise_seed=np.asarray(noise_seed), train_noise_direction=train_noise,
                   held_noise_direction=held_noise)
    bands = {}
    for key, electrical, clean, held in (
        ("low", LOW_ELECTRICAL, fields["clean"], fields["heldout_master_clean"]),
        ("repeat", BASE_ELECTRICAL, train_clean, held_clean),
    ):
        sigma = ratio*np.linalg.norm(clean)/sqrt(clean.size)
        observed = clean+sigma*train_noise
        public.update({key+"_Y": observed, key+"_sigma": sigma, key+"_electrical": electrical})
        offline.update({key+"_clean": clean, key+"_held_clean": held, key+"_held_noisy": held+sigma*held_noise})
        bands[key] = dict(electrical=electrical, train_relative_noise=relative(observed, clean),
                          per_port_noise_rms=sigma)
    _atomic_npz(public_path, **public)
    _atomic_npz(private_path, **offline)
    _atomic_json(proof_path, _json_ready(dict(
        case=case_id, first_window=bands, common_train_sources=base.nt, common_receivers=base.nr,
        held_sources=len(plan["holdout"]), fine_1_lambda=proof, source_of_repeat="archived 384² 3λ clean fields",
        original_noise_source="archived original 3λ", shared_first_window_noise_seed=noise_seed,
    )))
    print(f"ACQUIRED {case_id} 1λ and repeat 3λ, "
          f"fine max residual={proof['largest_original_relative_residual']:.3g}, "
          f"wall={proof['wall_seconds']:.3f}s", flush=True)


def measured_bands(dataset, output, *, case_id=CASE):
    scan = load_online(dataset, case_id, HIGH_SIDE, low_points_per_wavelength=20)
    base = scan.low
    if scan.low_side != START_SIDE or base.electrical != BASE_ELECTRICAL:
        raise ValueError("The original 3λ band must use the frozen 60² material grid")
    grid = coords(START_SIDE)
    low_scan = replace(scan, side=START_SIDE, centers=grid, radius=DOMAIN_SIZE/(START_SIDE*sqrt(pi)),
                       roi_mask=np.sum(grid**2, axis=1) <= ROI_RADIUS**2, high=base)
    bands = {"base": base}
    with np.load(output/"START_BANDS_ONLINE.npz", allow_pickle=False) as observed:
        if (observed["case"].item() != case_id or not np.array_equal(observed["tx_index"], base.tx_index)
                or not np.array_equal(observed["rx_index"], base.rx_index)
                or not np.array_equal(observed["mask"], base.mask)):
            raise ValueError("The first-window measurements must use the common measured ports")
        for key, electrical in (("low", LOW_ELECTRICAL), ("repeat", BASE_ELECTRICAL)):
            if observed[key+"_electrical"].item() != electrical:
                raise ValueError(f"Incorrect first-window band for {key}")
            B, S = port_model(START_SIDE, electrical, base.tx_angles, base.rx_angles) if key == "low" else (base.B, base.S)
            bands[key] = replace(base, electrical=electrical, k=2*pi*electrical/DOMAIN_SIZE,
                                 B=B, S=S, Y=observed[key+"_Y"], noise_sigma=observed[key+"_sigma"].item())
    return low_scan, scan, bands


def smooth(material, side, roi):
    pixels = SMOOTHING_LENGTH*side/DOMAIN_SIZE
    return gaussian_filter(material.reshape(side, side), pixels, mode="constant").reshape(-1)*roi


def born_ports(band, direction):
    return (band.S @ (direction[:, None]*band.B))[band.mask]


def air_correlation(band):
    masked = np.where(band.mask, band.Y, 0.)
    energy = float(np.vdot(masked, masked).real)
    if not energy > 0.:
        raise ValueError("The first-window observation must have positive energy")
    correlation = np.sum(band.B.conj()*(band.S.conj().T @ masked), axis=1)
    return correlation, masked[band.mask], energy


def air_descent(band):
    correlation, observed, energy = air_correlation(band)
    return correlation.real/energy, observed, energy


def ray_from_air(scan, band, *, device, settings, started, cpu_started, rule, first_improving=False):
    cutoff = started+WINDOW_SECONDS
    worker = InversionBand(scan, band, device, settings, started, cpu_started)
    air = worker.audit(torch.zeros_like(worker.upper), "air", cutoff)
    if first_improving and air is None:
        raise RuntimeError("The paid 1λ air audit did not qualify before the window closed")
    port_correlation, observed, data_energy = air_correlation(band)
    descent = port_correlation.real/data_energy
    if rule == "magnitude":
        direction = smooth(np.abs(port_correlation)*scan.roi_mask, scan.side, scan.roi_mask)
    else:
        direction = np.maximum(smooth(descent, scan.side, scan.roi_mask), 0.)
    peak = direction.max()
    step, derivative, gradient_check = 0., 0., 0.
    if peak > 0.:
        direction /= peak
        p = born_ports(band, direction)
        denominator = float(np.vdot(p, p).real)
        correlation = float(np.vdot(p, observed).real)
        derivative = -correlation/data_energy
        gradient_check = abs(derivative+float(descent @ direction))
        if gradient_check > 1.e-9:
            raise RuntimeError("Air gradient and direct Born contraction disagree")
        if denominator > 0.:
            step = float(np.clip(correlation/denominator, 0., settings.upper))
    probes = []
    if rule == "magnitude" and peak > 0.:
        probes = [(amplitude, f"air_magnitude_peak_{amplitude:g}") for amplitude in (1., 2., 4., 8., 16.)]
    elif step > 0.:
        probes = [(.5*step, "air_ray_half"), (step, "air_ray_full")]
    for amplitude, stage in probes:
        material = torch.as_tensor(amplitude*direction, dtype=torch.float32, device=device)
        candidate = worker.audit(material, stage, cutoff)
        if first_improving and candidate is not None and candidate.row["phi"] < air.row["phi"] and torch.any(material):
            break
    if worker.best is None:
        raise RuntimeError("No paid original Maxwell candidate in the first window")
    proof = dict(electrical=band.electrical, rule=rule, linear_step=step, born_directional_derivative=derivative,
                 proposed_peak_material=[amplitude for amplitude, _ in probes],
                 adjoint_born_absolute_difference=gradient_check, selected=worker.best.row,
                 elapsed_s=perf_counter()-started, **worker.export())
    saved = dict(material=worker.best.material.detach().cpu().numpy().copy(), direction=direction,
                 candidates=np.asarray(worker.checkpoint_materials), predicted=np.asarray(worker.checkpoint_ports))
    return worker.best.material, saved, proof


@torch.no_grad()
def replay_routes(dataset, observations, output, rule):
    device = torch.device("cpu")
    settings = Settings(2*WINDOW_SECONDS, backend="scipy", graph=False)
    sealed = {}
    for label, (first, second) in ROUTES.items():
        folder = output/label
        receipt = folder/"ONLINE.json"
        if receipt.is_file() and (folder/"stage_0.npz").is_file() and (folder/"stage_1.npz").is_file():
            row = json.loads(receipt.read_text(encoding="utf-8"))
            if (row["bands"] != [first, second] or row["total_window_limit_s"] != 2*WINDOW_SECONDS
                    or row["first"].get("rule", "signed") != rule):
                raise ValueError("The existing warm route uses another comparison contract")
            sealed[label] = row
            continue
        started, cpu = perf_counter(), process_time()
        scan, _, bands = measured_bands(dataset, observations)
        material, arrays, first_proof = ray_from_air(scan, bands[first], device=device, settings=settings,
                                                      started=started, cpu_started=cpu, rule=rule)
        _atomic_npz(folder/"stage_0.npz", **arrays)
        final_cutoff = min(started+2*WINDOW_SECONDS, perf_counter()+WINDOW_SECONDS)
        _, arrays, second_proof = replay_window(scan, bands[second], material, device=device, settings=settings,
                                                 started=started, cpu_started=cpu, cutoff=final_cutoff)
        second_proof["electrical"] = bands[second].electrical
        counter = Counter()
        for stage in (first_proof, second_proof):
            counter.update(counts_of_run(dict(low=stage, high=None)))
        row = dict(bands=[first, second], first=first_proof, second=second_proof, costs=dict(counter),
                   total_window_limit_s=2*WINDOW_SECONDS, wall_s=perf_counter()-started, CPU_s=process_time()-cpu)
        _atomic_npz(folder/"stage_1.npz", **arrays)
        _atomic_json(receipt, _json_ready(row))
        sealed[label] = row
        print(f"SEALED {label}, 3λ train={second_proof['selected']['train_res']:.5f}, "
              f"wall={row['wall_s']:.3f}s", flush=True)
    return sealed


def air_geometry_diagnostic(bands, scan, fine, output):
    fine_truth = fine.material
    direction = smooth(pixel_average(fine_truth, FINE_SIDE, START_SIDE), START_SIDE, scan.roi_mask)
    active = np.flatnonzero(fine_truth)
    grid = coords(FINE_SIDE)[active]
    report = {}
    with np.load(output/"START_BANDS_OFFLINE.npz", allow_pickle=False) as truth:
        for key, band in (("low", bands["low"]), ("repeat", bands["repeat"])):
            p = born_ports(band, direction)
            observed = band.Y[band.mask]
            correlation = float(np.vdot(p, observed).real)
            b = source_matrix(grid, band.electrical, band.tx_angles)
            s = receiver_matrix(grid, FINE_SIDE, band.electrical, band.rx_angles)
            fine_born = s @ (fine_truth[active, None]*b)
            report[key] = dict(electrical=band.electrical,
                               macro_air_direction_cosine=correlation/(np.linalg.norm(p)*np.linalg.norm(observed)),
                               macro_air_directional_derivative=-correlation/np.linalg.norm(observed)**2,
                               fine_born_relative_error=relative(fine_born, truth[key+"_clean"]))
    return report


def diagnose_air(dataset, output):
    if not all((output/label/"ONLINE.json").is_file() for label in ROUTES):
        raise ValueError("All start-band routes must be sealed before diagnosing directions")
    scan, _, bands = measured_bands(dataset, output)
    results = {}
    for key, band in bands.items():
        descent, _, _ = air_descent(band)
        filtered = smooth(descent, START_SIDE, scan.roi_mask)[scan.roi_mask]
        macro_adjoint = smooth(descent*scan.roi_mask, START_SIDE, scan.roi_mask)[scan.roi_mask]
        interior = descent[scan.roi_mask]
        results[key] = dict(electrical=band.electrical,
                            nonnegative_cone_descent_cells=int(np.count_nonzero(interior > 0.)),
                            max_descent=float(interior.max()),
                            min_descent=float(interior.min()),
                            filtered_positive_cells=int(np.count_nonzero(filtered > 0.)),
                            filtered_max_descent=float(filtered.max()),
                            filtered_min_descent=float(filtered.min()),
                            macro_cone_positive_cells=int(np.count_nonzero(macro_adjoint > 0.)),
                            macro_cone_max_descent=float(macro_adjoint.max()),
                            macro_cone_min_descent=float(macro_adjoint.min()))
    _atomic_json(output/"AIR_FIRST_ORDER.json", _json_ready(dict(case=CASE, cells=int(scan.roi_mask.sum()),
                                                               bands=results, smoothing_length=SMOOTHING_LENGTH)))


def ray_regularizer(direction, scale):
    regularizer = TorchRegularizer((START_SIDE, START_SIDE), width=19.5*32/START_SIDE)
    return float(regularizer.value(torch.as_tensor(scale*direction, dtype=torch.float64)))


def audit_low_frequency_ray(dataset, output):
    """Audit the frozen, offline smooth material ray in the original 1λ equation."""
    if not (output/"WARM_SCORES.json").is_file():
        raise ValueError("Start-band material scoring must be closed before the truth-ray audit")
    scan, _, bands = measured_bands(dataset, output)
    band = bands["low"]
    fine = load_offline(dataset, CASE, FINE_SIDE)
    generators = pixel_average(fine.material, FINE_SIDE, START_SIDE)*scan.roi_mask
    direction = smooth(generators, START_SIDE, scan.roi_mask)
    scales = (.25, .5, 1., 2.)
    if scales[-1]*direction.max() > Settings(2*WINDOW_SECONDS).upper:
        raise ValueError("A frozen offline ray point exceeds the common material box")
    descent, measured, energy = air_descent(band)
    predicted_derivative = -float(descent @ direction)
    contracted = -float(np.vdot(born_ports(band, direction), measured).real/energy)
    adjoint_derivative = -float(smooth(descent*scan.roi_mask, START_SIDE, scan.roi_mask) @ generators)
    with np.load(output/"START_BANDS_OFFLINE.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["held_tx"], fine.low.heldout_index):
            raise ValueError("The ray must use the frozen 1λ held-out transmitters")
        held_clean = archive["low_held_clean"]
    sources = np.r_[band.tx_angles, fine.low.heldout_angles]
    born_test_h = 1.e-4
    small_ports = [np.zeros_like(band.Y)]
    small_objectives, paid = [.5], []
    for scale in born_test_h*np.arange(1, 5):
        at = perf_counter()
        ports, solve = predict(scale*direction, START_SIDE, band.electrical, band.tx_angles, band.rx_angles)
        small_ports.append(ports)
        small_objectives.append(.5*relative(ports[band.mask], measured)**2)
        paid.append(dict(scale=scale, original_forward=solve, wall_s=perf_counter()-at))
    derivative_fd = float(np.asarray([-25., 48., -36., 16., -3.]) @ small_objectives/(12*born_test_h))
    wide_ports, rows = [], []
    for scale in scales:
        at = perf_counter()
        ports, solve = predict(scale*direction, START_SIDE, band.electrical, sources, band.rx_angles)
        wide_ports.append(ports)
        r = relative(ports[:, :band.nt][band.mask], measured)
        penalty = ray_regularizer(direction, scale)
        rows.append(dict(scale=scale, half_data_objective=.5*r*r, regularizer=penalty,
                         full_objective=.5*r*r+penalty, train_error=r,
                         held_error=relative(ports[:, band.nt:], held_clean),
                         original_forward=solve, wall_s=perf_counter()-at))
        print(f"ORIGINAL 1λ RAY at {scale:g}, train={r:.5f}, held={rows[-1]['held_error']:.5f}", flush=True)
    _atomic_npz(output/"AIR_TRUTH_RAY.npz", direction=direction, finite_difference_ports=np.stack(small_ports),
                ray_ports=np.stack(wide_ports), rx=band.rx_index, train_tx=band.tx_index,
                held_tx=fine.low.heldout_index, observed=band.Y, held_clean=held_clean)
    _atomic_json(output/"AIR_TRUTH_RAY.json", _json_ready(dict(
        case=CASE, role="offline existence diagnostic using the area-averaged true material",
        air_half_data_objective=.5, air_full_objective=.5, air_directional_derivative=predicted_derivative,
        born_contraction=contracted, conic_adjoint_derivative=adjoint_derivative,
        forward_difference_h=born_test_h, forward_difference_derivative=derivative_fd,
        forward_difference_absolute_error=abs(derivative_fd-predicted_derivative),
        small_objectives=small_objectives, finite_difference_solves=paid, ray=rows)))


def plot_truth_ray(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyze_a import save_figure

    proof = json.loads((output/"AIR_TRUTH_RAY.json").read_text(encoding="utf-8"))
    rows = proof["ray"]
    scales = [0., *(row["scale"] for row in rows)]
    fig, (overview, near_air) = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    overview.plot(scales, [1., *(row["train_error"] for row in rows)], "o-", label="Training", color="#28769b")
    overview.plot(scales, [1., *(row["held_error"] for row in rows)], "s--", label="Held transmitters",
                  color="#ad5a29")
    overview.axhline(1., color="#627279", linewidth=.8, alpha=.7)
    overview.set(xlabel="Scale of smoothed material", ylabel="Original relative field error")
    overview.legend(frameon=False, loc="lower left")
    steps = np.arange(len(proof["small_objectives"]))*proof["forward_difference_h"]
    changes = np.asarray(proof["small_objectives"])-proof["air_half_data_objective"]
    near_air.plot(steps, changes, "o", label="Original Maxwell", color="#28769b")
    near_air.plot(steps, proof["air_directional_derivative"]*steps, "--", label="Born tangent", color="#ad5a29")
    near_air.set(xlabel="Scale near air", ylabel="Change in half data objective")
    near_air.legend(frameon=False)
    for axis in (overview, near_air):
        axis.grid(alpha=.2)
    fig.suptitle("Lossless 1λ sweep along a smoothed reference-material ray")
    save_figure(fig, output, "air_truth_ray")


def audit_transfer_pool(dataset, output):
    folder = output/"finite_amplitude"/"low_1_to_3"
    receipt = json.loads((folder/"ONLINE.json").read_text(encoding="utf-8"))
    first = receipt["first"]
    if first.get("rule") != "magnitude" or first["electrical"] != LOW_ELECTRICAL:
        raise ValueError("The transfer pool must come from the sealed measured 1λ magnitude route")
    _, _, bands = measured_bands(dataset, output)
    band = bands["base"]
    fine = load_offline(dataset, CASE, FINE_SIDE)
    sources = np.r_[band.tx_angles, fine.low.heldout_angles]
    reference, _ = fine.low.holdout_for(band.rx_index)
    with np.load(folder/"stage_0.npz", allow_pickle=False) as archive:
        candidates = archive["candidates"]
    rows, prediction_arrays = [], {}
    for event in first["events"]:
        if "array_index" not in event or not event["qualified"] or not event["accepted_time"]:
            continue
        index = event["array_index"]
        material = candidates[index]
        at, cpu = perf_counter(), process_time()
        row = dict(index=index, stage=event["stage"], material_peak=float(material.max()),
                   one_train_error=event["train_res"], one_objective=event["phi"],
                   selected_in_first_window=index == first["selected"]["array_index"])
        try:
            fields, proof = predict(material, START_SIDE, band.electrical, sources, band.rx_angles)
        except RuntimeError as error:
            row.update(qualified=False, reason=str(error))
        else:
            r = relative(fields[:, :band.nt][band.mask], band.Y[band.mask])
            objective = .5*r*r+ray_regularizer(material, 1.)
            row.update(qualified=True, three_train_error=r, three_objective=objective,
                       equal_weight_two_band_objective=.5*(event["phi"]+objective),
                       three_held_error=relative(fields[:, band.nt:], reference), forward=proof)
            prediction_arrays[f"ports_{index}"] = fields
        row.update(offline_wall_s=perf_counter()-at, offline_CPU_s=process_time()-cpu)
        rows.append(row)
        print(f"TRANSFER {row['stage']} 1λ={row['one_train_error']:.5f}, "
              f"3λ={row.get('three_train_error')}, qualified={row['qualified']}", flush=True)
    _atomic_npz(output/"TRANSFER_POOL.npz", rx=band.rx_index, train_tx=band.tx_index,
                held_tx=fine.low.heldout_index, measured=band.Y, held_clean=reference, **prediction_arrays)
    _atomic_json(output/"TRANSFER_POOL.json", _json_ready(dict(
        case=CASE, candidate_source=str(folder/"stage_0.npz"),
        role="Offline exact 3λ re-evaluation of every qualified first-window 1λ candidate",
        online_transfer=receipt["second"]["anchored"], rows=rows)))


def score_routes(dataset, observations, output, sealed):
    low_scan, scan, bands = measured_bands(dataset, observations)
    truth = load_offline(dataset, CASE, HIGH_SIDE)
    fine = load_offline(dataset, CASE, FINE_SIDE)
    target_60 = pixel_average(fine.material, FINE_SIDE, START_SIDE)
    high = scan.high
    sources = np.r_[high.tx_angles, truth.high.heldout_angles]
    reference, _ = truth.high.holdout_for(high.rx_index)
    results = {}
    images = [(truth.material, "Pixel-averaged reference")]
    titles = {"original_3_to_3": "3 → 3 λ", "repeat_3_to_3": "3′ → 3 λ", "low_1_to_3": "1 → 3 λ"}
    start = perf_counter()
    for label, row in sealed.items():
        folder = output/label
        with np.load(folder/"stage_1.npz", allow_pickle=False) as saved:
            material = saved["material"]
        tensor = torch.from_numpy(material.reshape(1, 1, START_SIDE, START_SIDE))
        lifted = functional.interpolate(tensor, (HIGH_SIDE, HIGH_SIDE), mode="bilinear",
                                        align_corners=False).numpy().reshape(-1)
        lifted = np.where(scan.roi_mask, lifted, 0.)
        scored = dict(warm_60=score_material(material, target_60),
                      warm_160=score_material(lifted, truth.material),
                      train_3_lambda=row["second"]["selected"]["train_res"], costs=row["costs"],
                      wall_s=row["wall_s"], CPU_s=row["CPU_s"])
        started, cpu = perf_counter(), process_time()
        try:
            fields, proof = predict(lifted, HIGH_SIDE, high.electrical, sources, high.rx_angles)
        except RuntimeError as error:
            scored["original_10_lambda"] = dict(qualified=False, reason=str(error))
            _atomic_npz(folder/"LIFTED_WARM.npz", material_after_hop=lifted)
        else:
            train, held = fields[:, :high.nt], fields[:, high.nt:]
            scored["original_10_lambda"] = dict(qualified=True, forward=proof,
                                               train_relative_error=relative(train[high.mask], high.Y[high.mask]),
                                               held_relative_error=relative(held, reference))
            _atomic_npz(folder/"LIFTED_WARM.npz", material_after_hop=lifted, train=train, held=held,
                        held_tx=truth.high.heldout_index, rx=high.rx_index)
        scored["offline_10_lambda_wall_s"] = perf_counter()-started
        scored["offline_10_lambda_CPU_s"] = process_time()-cpu
        results[label] = scored
        material_score = scored["warm_160"]
        images.append((lifted, f"{titles[label]}\nL2 {material_score['rel_l2']:.3f}   IoU {material_score['iou']:.3f}"))
        print(f"SCORE {label}, L2={scored['warm_160']['rel_l2']:.5f}, "
              f"IoU={scored['warm_160']['iou']:.5f}, "
              f"10λ train={scored['original_10_lambda'].get('train_relative_error')}", flush=True)
    diagnostics = air_geometry_diagnostic(bands, low_scan, fine, observations)
    plot_materials(output, HIGH_SIDE, Settings(2*WINDOW_SECONDS).upper, images)
    _atomic_json(output/"WARM_SCORES.json", _json_ready(dict(case=CASE, shape_side=START_SIDE, next_side=HIGH_SIDE,
                 common_window_s=WINDOW_SECONDS, air_macro_diagnostic=diagnostics, routes=results,
                 offline_wall_s=perf_counter()-start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "replay", "diagnose", "truth-ray", "finite-amplitude",
                                           "plot-truth-ray", "transfer-check"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.action == "acquire":
        acquisition(args.data, args.out)
    elif args.action == "diagnose":
        diagnose_air(args.data, args.out)
    elif args.action == "truth-ray":
        audit_low_frequency_ray(args.data, args.out)
        plot_truth_ray(args.out)
    elif args.action == "plot-truth-ray":
        plot_truth_ray(args.out)
    elif args.action == "transfer-check":
        audit_transfer_pool(args.data, args.out)
    else:
        rule = "magnitude" if args.action == "finite-amplitude" else "signed"
        output = args.out/"finite_amplitude" if rule == "magnitude" else args.out
        sealed = replay_routes(args.data, args.out, output, rule)
        score_routes(args.data, args.out, output, sealed)


if __name__ == "__main__":
    main()
