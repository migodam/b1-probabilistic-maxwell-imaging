"""Paired high-SNR pattern-count replay for the six existing 3D specimens."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# Imports evaluate's single-thread environment before NumPy.
from evaluate import Holdouts, near_gate, read_arrays, reference_useful, save_csv, score_one

import numpy as np

from acquire import HERE, _development_noise, rms, save_npz
from design import MAIN_RON, loads, time_budget
from fit import fit_one, initialize
from network import cable, load, z_to_s


KIND = "3d"
ROUNDS = {
    "initial": tuple((p, k, ron, loss, 95) for p in (2, 4) for k, ron, loss in
                     ((10, 2, 0), (60, 2, 0), (60, 5, 0), (60, 2, 3))),
    "bracket": ((4, 10, 2, 0, 85), (4, 10, 5, 0, 95), (4, 10, 2, 1.5, 95), (4, 10, 2, 3, 95)),
    "budget120": ((4, 10, 2, 0, 95),),
}


def replay_inputs(evidence, round_name):
    """Recreate sessions using exactly the original receiver noise directions."""
    original = read_arrays(evidence / "legal_3d.npz")
    sealed = read_arrays(evidence / "sealed_3d.npz")
    contract = json.loads((evidence / "fit_contract_3d.json").read_text())
    source_conditions = contract["conditions"]
    replay = {key: original[key] for key in ("objects", "axes", "z_empty_coarse", "z_empty_fine")}
    sessions = ROUNDS[round_name]
    references = {f"full_s{snr}": source_conditions[f"full_s{snr}"] for _, _, _, _, snr in sessions}
    for reference in references:
        replay[f"{reference}_raw"] = original[f"{reference}_raw"]
    replay_sealed = {}
    conditions = {}
    s_empty = z_to_s(original["z_empty_fine"])[0]
    z_offset = original["z_empty_fine"] - original["z_empty_coarse"]
    dev_fine = z_to_s(sealed["zdev_ref"])[0]
    dev_calibrated = z_to_s(sealed["zdev_coarse"] + z_offset)[0]

    for p in sorted({p for p, *_ in sessions}):
        prefix = f"p{p}"
        seed_session = f"{prefix}_k60"
        active = replay[f"{prefix}_active"] = original[f"{prefix}_active"]
        codes = replay[f"{prefix}_code"] = original[f"{prefix}_code"]
        blank = replay[f"{prefix}_code_blank"] = original[f"{prefix}_code_blank"]
        noise = ((original[f"{seed_session}_raw"] - sealed[f"{seed_session}_before_noise"])
                 / source_conditions[seed_session]["thermal_sigma"])
        drift, tolerances = sealed[f"{prefix}_cable"], sealed[f"{prefix}_tolerance"]
        original_blank = np.stack([
            cable(load(s_empty, active, loads(blank, ron=MAIN_RON, tolerance=tolerance))[0], session_drift)
            for session_drift, tolerance in zip(drift, tolerances)
        ])
        blank_noise = ((original[f"{seed_session}_blank"] - original_blank)
                       / source_conditions[seed_session]["blank_sigma"])
        for p_case, k, resistance, loss, snr in sessions:
            if p_case != p:
                continue
            name = f"{prefix}_k{k}_r{resistance}_l{loss:g}_s{snr}"
            blank_source = f"{prefix}_r{resistance}_l{loss:g}_s{snr}"
            timing = time_budget(p, k, snr)
            gamma = loads(codes[:k], ron=resistance, loss=loss)
            gamma_blank = loads(blank, ron=resistance, loss=loss)
            difference = _development_noise(dev_fine, dev_calibrated, active, gamma)
            conditions[name] = dict(timing, type="internal", grid="fine", snr=snr, model_sigma=difference,
                                    n_active=p, k=k, ron=resistance, loss=loss, tolerance=True)
            clean, pre_noise, blank_before_noise, blank_bias = [], [], [], []
            nominal_blank = load(s_empty, active, gamma_blank)[0]
            for scattering, session_drift, tolerance in zip(sealed["s_train_clean"], drift, tolerances):
                target_gamma = loads(codes[:k], ron=resistance, loss=loss, tolerance=tolerance)
                blank_gamma = loads(blank, ron=resistance, loss=loss, tolerance=tolerance)
                wave = load(scattering, active, target_gamma)[0]
                wave_blank = load(s_empty, active, blank_gamma)[0]
                clean.append(wave)
                pre_noise.append(cable(wave, session_drift))
                blank_before_noise.append(cable(wave_blank, session_drift))
                blank_bias.append(rms(wave_blank - nominal_blank))
            pre_noise = np.stack(pre_noise)
            blank_raw = np.stack(blank_before_noise) + timing["blank_sigma"] * blank_noise
            if blank_source in source_conditions:
                known = min(k, original[f"{blank_source}_raw"].shape[1])
                replicated_prefix = (pre_noise[:, :known]
                                     + source_conditions[blank_source]["thermal_sigma"] * noise[:, :known])
                atol = 8 * np.finfo(float).eps
                if (not np.allclose(replicated_prefix, original[f"{blank_source}_raw"][:, :known], rtol=0, atol=atol)
                        or not np.allclose(blank_raw, original[f"{blank_source}_blank"], rtol=0, atol=atol)):
                    raise ValueError(f"existing K=30 acquisition could not be reproduced for {name}")
                blank_raw = original[f"{blank_source}_blank"]
            replay.update({
                f"{name}_raw": pre_noise + timing["thermal_sigma"] * noise[:, :k],
                f"{name}_blank": blank_raw,
                f"{name}_gamma": gamma,
                f"{name}_gamma_blank": gamma_blank,
            })
            replay_sealed.update({
                f"{name}_wave_clean": np.stack(clean),
                f"{name}_before_noise": pre_noise,
                f"{name}_blank_tolerance_rms": np.asarray(blank_bias),
            })
    return replay, sealed | replay_sealed, contract | {"conditions": conditions}, references


def _score(legal, sealed, contract, references, official, checkpoints, jobs, round_name, max_nfev):
    holdouts = Holdouts(KIND, contract["coarse"], sealed)
    s_empty = {grid: z_to_s(legal[f"z_empty_{name}"])[0] for grid, name in (("fine", "fine"), ("same", "coarse"))}
    cell_volume = float(np.prod([abs(np.mean(np.diff(axis))) for axis in legal["axes"]]))
    full = {}
    archive = {key: legal[key] for key in ("objects", "axes", "z_empty_coarse", "z_empty_fine")}
    for ref_label, settings in references.items():
        full[ref_label] = {}
        for index in range(len(legal["objects"])):
            filename = f"{ref_label}__full_vna__{index:02d}.npz"
            path = checkpoints / filename if round_name == "budget120" else official / KIND / filename
            result = read_arrays(path)
            score, (x, h1, h2) = score_one(KIND, ref_label, "full_vna", index, result, legal, sealed, settings,
                                          holdouts, s_empty, cell_volume)
            full[ref_label][index] = score
            if round_name == "budget120":
                suffix = f"{ref_label}__{index:02d}"
                archive.update({f"{suffix}_{key}": result[key] for key in ("S", "log_d", "prediction", "receipt")})
                archive.update({f"{suffix}_x": x, f"{suffix}_h1_pred": h1, f"{suffix}_h2_pred": h2})
    useful_counts = {label: sum(reference_useful(item) for item in group.values()) for label, group in full.items()}
    rows = []
    for label, method, index in jobs:
        path = checkpoints / f"{label}__{method}__{index:02d}.npz"
        result = read_arrays(path)
        row, (x, h1, h2) = score_one(KIND, label, method, index, result, legal, sealed, contract["conditions"][label],
                                     holdouts, s_empty, cell_volume)
        ref_label = f"full_s{row['snr']}"
        reference = full[ref_label][index]
        checks = near_gate(row, reference)
        row.update(checks, near_full=all(checks.values()), full_useful=reference_useful(reference),
                   full_useful_count=useful_counts[ref_label], full_condition=ref_label, max_nfev=max_nfev,
                   reference_replayed_at_same_budget=round_name == "budget120",
                   reference_nfev=reference["nfev"], reference_fit_stop=reference["stop"],
                   replay_round=round_name,
                   evidence_scope="paired_replay_same_six_3d_specimens")
        for metric in ("rel_l2", "iou", "h1_clean_norm", "h2_clean_norm", "inside_rel_l2", "bg_rms"):
            row[f"full_{metric}"] = reference[metric]
            row[f"{metric}_minus_full"] = row[metric] - reference[metric]
        rows.append(row)
        suffix = f"{label}__{index:02d}"
        archive.update({f"{suffix}_{key}": result[key] for key in ("S", "log_d", "prediction", "receipt")})
        archive.update({f"{suffix}_x": x, f"{suffix}_h1_pred": h1, f"{suffix}_h2_pred": h2})
    for label in contract["conditions"]:
        for key in ("raw", "blank", "gamma", "gamma_blank"):
            archive[f"{label}_{key}"] = legal[f"{label}_{key}"]
        for key in ("before_noise", "wave_clean"):
            archive[f"{label}_{key}"] = sealed[f"{label}_{key}"]
    archive.update({key: sealed[key] for key in ("h1_clean", "h2_clean", "h1_raw", "h2_raw", "truth", "truth_fine")})
    archive["contract"] = json.dumps(contract, ensure_ascii=False)
    return rows, archive


def run(evidence, official, output, workers, round_name):
    output.mkdir(parents=True, exist_ok=True)
    legal, sealed, contract, references = replay_inputs(evidence, round_name)
    max_nfev = 120 if round_name == "budget120" else 45
    jobs = [(label, "native", index) for label in contract["conditions"] for index in range(len(legal["objects"]))]
    fit_jobs = jobs.copy()
    if round_name == "budget120":
        fit_jobs += [(label, "full_vna", index) for label in references for index in range(len(legal["objects"]))]
    with TemporaryDirectory(prefix="port_pattern_sensitivity_") as work:
        path = Path(work)
        checkpoints = path / "fit"
        checkpoints.mkdir()
        save_npz(path / "legal_3d.npz", legal)
        fit_contract = contract | {"conditions": contract["conditions"] | references}
        (path / "fit_contract_3d.json").write_text(json.dumps(fit_contract))
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize,
                                 initargs=(KIND, path, checkpoints, max_nfev)) as pool:
            for done, (_, stop, _) in enumerate(pool.map(fit_one, fit_jobs), 1):
                if done % 6 == 0 or done == len(fit_jobs):
                    print(f"fit {done}/{len(fit_jobs)} {fit_jobs[done - 1][0]} {stop}", flush=True)
        rows, archive = _score(legal, sealed, contract, references, official, checkpoints, jobs, round_name, max_nfev)
        stem = "pattern_sensitivity" if round_name == "initial" else f"pattern_sensitivity_{round_name}"
        save_csv(output / f"{stem}.csv", rows)
        save_npz(output / f"{stem}.npz", archive)
        for label, settings in contract["conditions"].items():
            members = [row for row in rows if row["condition"] == label]
            print(label, f"near={sum(row['near_full'] for row in members)}/6",
                  f"full_useful={members[0]['full_useful_count']}/6",
                  f"rel={np.median([row['rel_l2'] for row in members]):.4f}",
                  f"iou={np.median([row['iou'] for row in members]):.4f}",
                  f"median_nfev={np.median([row['nfev'] for row in members]):.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--official", type=Path,
                        default=HERE.parents[1] / ".artifacts" / HERE.name / "checkpoints_frozen")
    parser.add_argument("--output", type=Path, default=HERE / "evidence")
    parser.add_argument("--workers", type=int, choices=(2, 3), default=3)
    parser.add_argument("--round", choices=tuple(ROUNDS), default="initial")
    args = parser.parse_args()
    run(args.evidence, args.official, args.output, args.workers, args.round)


if __name__ == "__main__":
    main()
