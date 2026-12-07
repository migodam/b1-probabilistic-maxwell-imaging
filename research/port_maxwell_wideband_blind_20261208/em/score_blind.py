"""Read sealed materials and independent waves only after the predictions exist."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from acquisition import make_fixture
from blind_models import CENTER, WIDTH, SIGMA, Chart, apply_load, make_array, upper_indices
from invert_blind import ARMS
from phantoms import profile


HELD = ("H1", "H2")


def metric(predicted, actual, exact):
    n = actual.size
    sigma = float(np.linalg.norm(predicted - actual) / (np.sqrt(n) * SIGMA))
    deterministic = float(np.linalg.norm(predicted-exact) / (np.sqrt(n) * SIGMA))
    threshold = float(np.sqrt(chi2.ppf(.975, 2*n) / (2*n)))
    return dict(sigma=sigma, deterministic_sigma=deterministic, observations=n,
                simultaneous_noise_threshold=threshold, passed=sigma <= threshold)


def material_metrics(recovered, truth):
    delta = (recovered - truth).reshape(-1, 9)
    true_norm = np.linalg.norm(truth.reshape(-1, 9), axis=1)
    iso_true = np.trace(truth, axis1=1, axis2=2) / 3
    iso_pred = np.trace(recovered, axis1=1, axis2=2) / 3
    inside, segmented = iso_true > .50, iso_pred > .50
    deviator = lambda field: field - np.trace(field, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    error_tensor = np.linalg.norm(deviator(recovered) - deviator(truth))
    return dict(rel_l2=float(np.linalg.norm(delta) / np.linalg.norm(true_norm)),
                rel_inside=float(np.linalg.norm(delta[inside]) / np.linalg.norm(true_norm[inside])),
                outside_rms=float(np.linalg.norm(delta[~inside]) / np.sqrt(np.sum(~inside))),
                volume_iou=float(np.sum(inside & segmented) / np.sum(inside | segmented)),
                anisotropic_rms=float(error_tensor / np.sqrt(len(truth))),
                iso_rel_l2=float(np.linalg.norm(iso_pred-iso_true)/np.linalg.norm(iso_true)))


def save_slices(dest, fields, truth, grid):
    size = len(grid)
    isotropic = {"truth": np.trace(truth, axis1=1, axis2=2).reshape(size, size, size)/3}
    cross = {"truth": truth[:, 0, 1].reshape(size, size, size)}
    for arm, result in fields.items():
        isotropic[arm] = np.trace(result, axis1=1, axis2=2).reshape(size, size, size) / 3
        cross[arm] = result[:, 0, 1].reshape(size, size, size)
    np.savez_compressed(dest, grid=grid, center=CENTER, **{"iso_"+k: v for k, v in isotropic.items()},
                        **{"xy_"+k: v for k, v in cross.items()})


def holdout_scores(args, material, packet, arm, variant, fixture_bank, save_path):
    reports, saved = {}, {}
    for block in HELD:
        grid = []
        for n in args.n:
            key = (n, block, float(packet["gap"]), float(packet["loss"]),
                   float(packet["reference"]), bool(packet["fixed_tuner"]))
            if key not in fixture_bank:
                array = make_array(gap=key[2], loss=key[3], reference=key[4])
                fixture_bank[key] = make_fixture(n, array, block, args.scheme, args.workers, fixed_tuner=key[5])
            fixture = fixture_bank[key]
            x = Chart(fixture.points, variant).evaluate(material, fixture.frequency)
            dz, _, residual, steps = fixture.state(x, tolerance=2e-9)
            wave, _ = apply_load(fixture.background, dz, fixture.array, block, arm)
            exact_physics, _ = apply_load(fixture.background, dz, fixture.array, block, "full")
            m, p = upper_indices(fixture.array, block)
            grid.append((wave[:, m, p], exact_physics[:, m, p], residual, steps))
        first, last = grid[-2], grid[-1]
        calc = lambda w1, w2: float(np.linalg.norm(w1-w2)/(np.sqrt(w1.size)*SIGMA))
        difference = calc(first[0],last[0])
        common_difference = calc(first[1],last[1])
        obs, reference = packet[f"{block}_observed"], packet[f"{block}_fine_waves"]
        reports[block] = {"grid_sigma": difference, "common_physics_grid_sigma": common_difference,
                          "grid_qualified": max(difference, common_difference) <= .25,
                          "own_model": metric(last[0], obs, reference), "common_physics": metric(last[1], obs, reference),
                          "residual": last[2], "iterations": last[3]}
        saved.update({f"{block}_model_wave": last[0], f"{block}_common_wave": last[1],
                      f"{block}_observed": obs, f"{block}_fine_reference": reference})
    np.savez_compressed(save_path, **saved)
    return reports


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    grid = (np.arange(args.volume) + .5) * WIDTH/args.volume - WIDTH/2
    points = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)+CENTER
    # Construct the chart slab-wise for ordinary consumer memory.
    pieces = {}
    sections = np.array_split(points, max(1, len(points)//6000))
    bank, reports, compact = {}, {}, []
    for truth_file in sorted((args.data / "sealed").glob("*.npz")):
        sample = truth_file.stem
        if args.identifiers and sample not in args.identifiers:
            continue
        # A joint case is scored only after all four matched arms are sealed.
        expected = {arm: args.predictions / f"{sample}__{arm}.npz" for arm in ARMS}
        if not all(path.is_file() for path in expected.values()):
            continue
        with np.load(truth_file, allow_pickle=False) as truth_archive:
            truth_packet = {name: truth_archive[name] for name in truth_archive.files}
        truth = profile(points, {name[6:]: v for name, v in truth_packet.items() if name.startswith("truth_")})
        with np.load(args.data/"legal"/truth_file.name, allow_pickle=False) as legal:
            meta = {key: legal[key] for key in ("gap", "loss", "reference", "fixed_tuner", "qualified")}
        packet = {**meta, **truth_packet}
        fields = {}
        reports[sample] = {}
        for arm, ent in expected.items():
            with np.load(ent, allow_pickle=False) as prediction:
                material = prediction["material"]
                train = float(prediction["training_rms_sigma"])
                seconds = float(np.sum(prediction["seconds"]))
                elapsed = float(prediction["elapsed_seconds"]) if "elapsed_seconds" in prediction else seconds
                variant = str(prediction["chart"]) if "chart" in prediction else "centered"
            if variant not in pieces:
                pieces[variant] = [Chart(section, variant) for section in sections]
            recovered = np.concatenate([chart.evaluate(material).real for chart in pieces[variant]])
            fields[arm] = recovered
            measurements = material_metrics(recovered, truth)
            output = args.out / f"{sample}__{arm}__held.npz"
            held = holdout_scores(args, material, packet, arm, variant, bank, output)
            grid_pass = all(h["grid_qualified"] for h in held.values())
            own_pass = all(h["own_model"]["passed"] for h in held.values())
            common_pass = all(h["common_physics"]["passed"] for h in held.values())
            summary = {"acquisition_grid_qualified": bool(meta["qualified"]), "train_sigma": train,
                       "seconds": seconds, "elapsed_seconds": elapsed, "material": measurements,
                       "held_waves": held, "both_held_grids_qualified": grid_pass,
                       "both_own_passed": own_pass, "both_common_passed": common_pass}
            reports[sample][arm] = summary
            compact.append(dict(observation_id=sample, arm=arm, train_sigma=train, seconds=seconds,
                                elapsed_seconds=elapsed, **measurements,
                                h1_sigma=held["H1"]["own_model"]["sigma"], h2_sigma=held["H2"]["own_model"]["sigma"],
                                h1_common_sigma=held["H1"]["common_physics"]["sigma"],
                                h2_common_sigma=held["H2"]["common_physics"]["sigma"],
                                acquisition_grid_qualified=bool(meta["qualified"]),
                                both_held_grids_qualified=grid_pass, both_passed=own_pass,
                                both_common_passed=common_pass))
            print(json.dumps(compact[-1]), flush=True)
        save_slices(args.out / f"{sample}__fields.npz", fields, truth, grid)
        (args.out / "summary.json").write_text(json.dumps(reports, indent=2)+"\n")
        with (args.out / "per_case.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(compact[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(compact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--identifiers", nargs="+")
    parser.add_argument("--volume", type=int, default=50)
    parser.add_argument("--n", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--scheme", choices=["spectral", "pulse", "spectral_surface", "pulse_surface"],
                        default="spectral_surface")
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
