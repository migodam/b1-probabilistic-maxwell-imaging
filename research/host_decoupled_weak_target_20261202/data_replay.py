"""Snapshot the earlier observations and create matched host-only controls."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
TM = HERE.parent / "tm_scattering_pathology_20261202"
LD = HERE.parent / "multifrequency_loss_dispersion_20261202"
WORK = HERE.parents[1] / ".artifacts" / HERE.name
LD_DATA = WORK.parent / LD.name


def folders(directory):
    public, private = directory / "public", directory / "private"
    for target in public, private:
        target.mkdir(parents=True, exist_ok=True)
    return public, private


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def write_manifest(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def single(target, parent):
    sys.path.insert(0, str(parent))
    from fine import FineTM
    from specimens import CASES, FINE, K, VIEWS, WIDTH, coarsen

    public, private = folders(target)
    index = []
    for case in CASES:
        private_source = parent / "data" / "private" / f"{case}.npz"
        shutil.copyfile(private_source, private / private_source.name)
        for aperture, view in VIEWS.items():
            source = parent / "data" / "public" / f"{case}__{aperture}.npz"
            shutil.copyfile(source, public / source.name)
            index.append({"id": source.stem, "specimen": case, "view": aperture,
                          "source": str(source.relative_to(parent)), "role": "inherited"})
        if case not in ("strong_weak", "closed_shell"):
            continue

        offline = read(private_source)
        null_name = case + "_null"
        chi_fine = np.where(offline["feature_fine"], 0, offline["chi_fine"])
        forward = FineTM(FINE, WIDTH, K, offline["source_angles"], offline["receivers_xy"])
        result = forward.solve(chi_fine.ravel())
        np.testing.assert_allclose(result["Y"], offline["Y_null"], rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(coarsen(chi_fine.ravel()), offline["chi_null"])
        null = dict(offline)
        null.update(chi_true=offline["chi_null"], chi_fine=chi_fine,
                    U_true=coarsen(result["U"]), J_true=coarsen(result["J"]),
                    E2_map=np.mean(abs(result["U"])**2, axis=1).reshape(FINE, FINE),
                    Y_clean=offline["Y_null"], Y_coarse=offline["Y_null_coarse"],
                    parent_truth=offline["chi_true"], positive_Y_clean=offline["Y_clean"],
                    support_fine=chi_fine > 0, support_fraction=coarsen((chi_fine > 0).ravel()))
        for key in ("Y_strong", "Y_weak", "Y_host_delta", "Y_weak_alone", "J2_strong",
                    "J2_weak", "J2_weak_alone", "E2_core", "E2_host_core", "E2_incident_core",
                    "E2_air", "E2_incident_air", "Y_filled", "Y_filled_coarse", "Y_micro",
                    "Y_micro_coarse", "micro_chi_fine", "micro_tiles"):
            null.pop(key, None)
        np.savez_compressed(private / f"{null_name}.npz", **null)
        for aperture, view in VIEWS.items():
            origin_id = f"{case}__{aperture}"
            obs_id = f"{null_name}__{aperture}"
            fit = read(public / f"{origin_id}.npz")
            paired_noise = fit["Y"] - offline["Y_clean"][view]
            clean_null = offline["Y_null"][view]
            fit.update(Y=clean_null + paired_noise, observation_id=obs_id)
            np.savez_compressed(public / f"{obs_id}.npz", **fit)
            index.append({"id": obs_id, "specimen": null_name, "view": aperture,
                          "source": f"parent fine Y_null and {origin_id} physical noise",
                          "role": "generated host-only", "pair": origin_id,
                          "noise_sigma": float(fit["noise_sigma"]),
                          "relative_noise_realized": float(np.linalg.norm(paired_noise) / np.linalg.norm(clean_null)),
                          "fine_max_state_residual": float(result["max_relative_residual"])})
    write_manifest(target / "manifest.json", {"observations": index})


def multi(target, parent, stored):
    sys.path.insert(0, str(parent))
    from design import AMPLITUDE, FINE_H, FREQ, H, TRAIN_R, TRAIN_S, make_waves, observation_id

    public, private = folders(target)
    index = []
    name = "closed_shell"
    meta = json.loads((stored / "acquisition.json").read_text())
    geometry = read(stored / "observations" / f"{name}_geometry.npz")
    np.savez_compressed(private / "closed_shell_geometry.npz", **geometry)
    for view, step, frac_name in (("primary", H, "frac"), ("h50", FINE_H, "frac_fine")):
        original_id = observation_id(name, "C", view)
        old = read(stored / "observations" / f"{original_id}.npz")
        idx = np.ix_(np.arange(len(FREQ)), TRAIN_R, TRAIN_S)
        frac = geometry[frac_name]
        old_id = f"closed_shell_debye__{view}"
        null_id = f"closed_shell_debye_null__{view}"
        base_public = dict(frequencies_ghz=FREQ, noise_sigma=meta["noise_complex_rms"],
                           amplitude=AMPLITUDE, train_rx=TRAIN_R, train_tx=TRAIN_S)
        np.savez_compressed(public / f"{old_id}.npz", Y=old["observed"][idx],
                            observation_id=old_id, **base_public)
        np.savez_compressed(private / f"{old_id}.npz", **old)
        region = old["region_q"].copy()
        region[:, 1] = 0
        waves = make_waves(step=step)
        clean_null = AMPLITUDE * np.asarray([wave.solve(q)[0] for wave, q in zip(waves, region @ frac, strict=True)])
        measured_null = clean_null + old["noise"]
        np.savez_compressed(public / f"{null_id}.npz", Y=measured_null[idx],
                            observation_id=null_id, **base_public)
        np.savez_compressed(private / f"{null_id}.npz", clean=clean_null,
                            observed=measured_null, noise=old["noise"], region_q=region,
                            positive_region_q=old["region_q"], f_ghz=FREQ)
        index.extend([dict(id=old_id, role="inherited", source=original_id),
                      dict(id=null_id, role="generated host-only", pair=old_id, fine_step_m=step)])
        print(f"{view}: dual observations ready", flush=True)
    write_manifest(target / "manifest.json", {"observations": index, "parent_acquisition": meta})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("single", "multi"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--tm", type=Path, default=TM)
    parser.add_argument("--ld-src", type=Path, default=LD)
    parser.add_argument("--ld-data", type=Path, default=LD_DATA)
    args = parser.parse_args()
    if args.mode == "single":
        single(args.work / "single" / "data", args.tm)
    else:
        multi(args.work / "multi" / "data", args.ld_src, args.ld_data)
