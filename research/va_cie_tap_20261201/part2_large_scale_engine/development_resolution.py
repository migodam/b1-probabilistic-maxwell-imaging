"""Measure fine-to-coarse propagation mismatch on the exposed development materials."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import assets
from inverse_physics import BandModel, TorchGreen
from large_data import _atomic_json, _atomic_npz, angles, coords, make_kernel, pixel_average, port_model
from multiband_data import FINE_SIDE, SCHEDULES, load_offline, load_online
from score_part2 import ScoreOptions, evaluate_holdout


@torch.no_grad()
def probe(data, output, *, dense_edges=False):
    device = torch.device("cpu")
    estimates, predictions = [], {}
    for scale, target in ((6, 96), (8, 128)):
        case = f"part2_dev_{scale}l"
        truth = load_offline(data, case, FINE_SIDE)
        frequencies = SCHEDULES[scale]["dense"][1:-1] if dense_edges else (1, 3, scale)
        for frequency in frequencies:
            started = perf_counter()
            scan = load_online(data, case, target, frequencies=(frequency,), points_per_wavelength=24)
            side = scan.band_sides[0]
            band = scan.bands[0]
            reference = next(b for b in truth.bands if b.electrical == frequency)
            assert np.array_equal(reference.master_tx_index, band.tx_index)
            assert np.array_equal(reference.master_rx_index, band.rx_index)
            x = pixel_average(truth.material, FINE_SIDE, side)
            model = BandModel(band, (side, side), (coords(side)**2).sum(1) <= .25, device,
                              dict(upper=20., backend="scipy", restart=48, maxiter=240), started)
            row = model.audit(torch.as_tensor(x, device=device), perf_counter()+120,
                              stage="projected_truth_diagnostic", select=False)
            if row is None:
                raise RuntimeError(f"Original projected material did not qualify for {case}/{frequency}")
            field = row.prediction.cpu().numpy()
            row.close()
            clean_drift = np.linalg.norm((field-reference.clean)[band.mask])/np.linalg.norm(reference.clean[band.mask])
            options = ScoreOptions(data, output.parent, output.parent, str(device), "scipy", False, 240, 48)
            blind, proof = evaluate_holdout(x, side, reference, options)
            key = f"{case}_{frequency}lambda_{side}sq"
            predictions[key+"_material"] = x
            predictions[key+"_training"] = field
            if blind is not None:
                predictions[key+"_holdout"] = blind
            estimates.append(dict(id=case, frequency=frequency, side=side, target=target,
                                  fine_to_coarse_clean_training_relative_error=float(clean_drift),
                                  noisy_training_relative_error=row.row["train_residual"],
                                  blind_field=proof, cost=model.receipts))
    _atomic_npz(output.with_suffix(".npz"), **predictions)
    _atomic_json(output.with_suffix(".json"), dict(offline_only=True, cases=estimates))
    print([(x["id"], x["frequency"], round(x["fine_to_coarse_clean_training_relative_error"], 5),
            x["blind_field"].get("held_source_common_rx_clean"))
           for x in estimates], flush=True)


@torch.no_grad()
def probe_born(data, output):
    rows, predictions = [], {}
    device = torch.device("cpu")
    for scale in (6, 8):
        case = f"part2_dev_{scale}l"
        truth = load_offline(data, case, FINE_SIDE)
        material = torch.from_numpy(truth.material.reshape(-1, 1))
        for band in (b for b in truth.bands if b.electrical in (1, 3)):
            frequency = band.electrical
            green = TorchGreen(make_kernel(FINE_SIDE, frequency), (FINE_SIDE, FINE_SIDE),
                               Counter(), device=device, dtype=torch.complex128)
            training = angles(band.master_tx_index)
            sources = np.concatenate((training, band.heldout_angles))
            incident, receivers = port_model(FINE_SIDE, frequency, sources, band.rx_angles)
            receivers = torch.from_numpy(receivers)
            first = material*torch.from_numpy(incident)
            second = torch.cat([material*green.apply(chunk) for chunk in first.split(8, dim=1)], dim=1)
            fields = [(receivers @ current).numpy() for current in (first, first+second)]
            series_ratio = (second.norm(dim=0)/first.norm(dim=0)).numpy()
            for name, indices, clean, noisy in (
                ("train", slice(0, len(training)), band.clean, band.noisy),
                ("blind", slice(len(training), None), band.y_holdout_clean, band.y_holdout_noisy),
            ):
                reference = np.linalg.norm(clean)
                errors = [float(np.linalg.norm(field[:, indices]-clean)/reference) for field in fields]
                key = f"{case}_{frequency}lambda_{name}"
                predictions.update({key+"_first": fields[0][:, indices], key+"_second_sum": fields[1][:, indices]})
                rows.append(dict(id=case, frequency=frequency, subset=name,
                                 sources=clean.shape[1], peak_chi=float(material.max()),
                                 first_born_relative=errors[0], second_born_sum_relative=errors[1],
                                 noise_relative=float(np.linalg.norm(noisy-clean)/reference),
                                 next_current_term_ratio_median=float(np.median(series_ratio[indices]))))
    _atomic_npz(output.with_suffix(".npz"), **predictions)
    _atomic_json(output.with_suffix(".json"), dict(offline_only=True, side=FINE_SIDE, cases=rows))
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--born-only", action="store_true", help="Compare two Born truncations with frozen fine-grid development fields.")
    group.add_argument("--dense-edges", action="store_true", help="Check model mismatch on the additional dense-route frequency bands.")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.born_only:
        probe_born(args.data, args.out)
    else:
        probe(args.data, args.out, dense_edges=args.dense_edges)
