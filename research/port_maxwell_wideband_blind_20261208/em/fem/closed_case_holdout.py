"""Independent H(curl) holdout audit after a complete four-arm score is sealed."""

import argparse
import json
from pathlib import Path

import ngsolve as ng
import numpy as np

from acquisition import qualify_pair
from assemble_qualified import load_grid
from blind_models import (CENTER, EPS_BACKGROUND, OBS_BLOCKS, WIDTH, apply_load, frequency_for,
                          make_array, select_array, upper_indices)
from dev_reference import smooth_profile
from mac_memory_slot import reserve_mac_memory_slot
from pec_vie import circuit_impedance, green_at
from phantoms import contrast
from scattered import reference_options, solve_scattered
from score_blind import metric


def run(args):
    study, sample, block = args.study, args.case, args.block
    if not (study / "scores" / sample / "summary.json").is_file():
        raise ValueError("Run this independent audit after the four-arm case is scored")
    qualified = study / "qualified"
    with np.load(qualified / "legal" / f"{sample}.npz", allow_pickle=False) as legal:
        if not bool(legal["qualified"]):
            raise ValueError("The frozen acquisition case must be qualified")
        array = select_array(make_array(float(legal["gap"]), float(legal["loss"]), float(legal["reference"])), block)
        stable_tuning = bool(legal["fixed_tuner"])
        native_n = int(legal["reference_n"][OBS_BLOCKS.index(block)])
    with np.load(qualified / "sealed" / f"{sample}.npz", allow_pickle=False) as paper:
        phantom = {key[6:]: paper[key] for key in paper.files if key.startswith("truth_")}
    _, volume = next((n, pair) for n, pair in load_grid(study / "blind_data" / "reference", sample, block, "spectral")
                     if n == native_n)
    f = frequency_for(block)
    tuning = circuit_impedance(green_at(1., EPS_BACKGROUND), array, 17)[1] if stable_tuning else None
    z, _ = circuit_impedance(green_at(f, EPS_BACKGROUND), array, 17, tuning=tuning, frequency=f)
    args.out.mkdir(parents=True, exist_ok=True)
    spectra = []
    for order in args.orders:
        prefix = args.out / f"{sample}__{block}_fem_p2{order}"
        path = prefix.with_suffix(".npz")
        if not path.exists():
            reserve_mac_memory_slot("三维 NGSolve 持出重解")
            opts = reference_options(prefix, order=2, target_order=order, threads=args.threads, block=block,
                                     h=.26, h_target=.05, surface_order=15, cheb=25, vox=75, quad=9,
                                     quadratic_interp=True, fit_shoulders=True, volume_born=True,
                                     symmetric=True, condense=True, bddc=True, inverse="sparsecholesky")
            def evaluate(points, frequency):
                return contrast(points, phantom, frequency)
            with ng.TaskManager():
                dz, born, correction, stats = solve_scattered(array, smooth_profile(phantom), CENTER, WIDTH,
                    f, opts, numeric_contrast=evaluate, ellipsoids=phantom)
            waves, _ = apply_load(z, dz, array, block)
            removed, _ = apply_load(z, dz, array, block, "drop_feedback")
            tmp = prefix.with_suffix(".partial.npz")
            np.savez_compressed(tmp, waves=waves, drop_feedback=removed, z=z, dz=dz, born=born, correction=correction)
            prefix.with_suffix(".json").write_text(json.dumps(stats, indent=2)+"\n")
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as archive:
            spectra.append({key: archive[key] for key in archive.files})
    comparisons = dict(fem_increment=qualify_pair(spectra[-2], spectra[-1], array, block),
                       independent_fine=qualify_pair(spectra[-1], volume, array, block))
    maximum = max(row["grid_sigma"] for pair in comparisons.values() for row in pair)
    if not np.allclose(spectra[-1]["z"], volume["z"], atol=2e-12, rtol=2e-12):
        raise ValueError("The two model families use different empty reference planes")
    i, j = upper_indices(array, block)
    independent_fine = spectra[-1]["waves"][:, i, j]
    score_path = study / "scores_refined" / sample
    if not (score_path / "summary.json").exists():
        score_path = study / "scores" / sample
    alternative, records = {}, {"fem_exact": independent_fine}
    for path in sorted(score_path.glob(f"{sample}__*__held.npz")):
        arm = path.stem.split("__")[1]
        with np.load(path, allow_pickle=False) as inputs:
            expected = inputs[f"{block}_fine_reference"]
            original = inputs[f"{block}_observed"]
            prediction = inputs[f"{block}_common_wave"]
        if not np.array_equal(expected, volume["waves"][:, i, j]):
            raise ValueError("The frozen held reference differs from its acquisition archive")
        remeasured = independent_fine + (original - expected)
        alternative[arm] = metric(prediction, remeasured, independent_fine)
        records.update(fem_plus_original_noise=remeasured, spectral_observed=original,
                       **{f"prediction_{arm}": prediction})
    np.savez_compressed(args.out / f"{sample}__{block}_remeasured.npz", **records)
    result = dict(case=sample, block=block, fem_orders=args.orders, reference_n=native_n,
                  gate_passed=maximum <= .25, maximum_grid_sigma=maximum, comparisons=comparisons,
                  full_physics_replay_on_fem_with_preserved_noise=alternative)
    (args.out / f"{sample}__{block}_summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--case", required=True)
    parser.add_argument("--block", choices=("H1", "H2"), default="H1")
    parser.add_argument("--orders", nargs=2, type=int, default=[3,4])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
