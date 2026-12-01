"""Offline original-frequency scoring and the prespecified promotion gate."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from stage_model import build_operator


ARMS = ("no_loss", "full_space", "free_complex", "selective", "multistart")
MICROSCOPIC_NAMES = dict(zip(ARMS, ("original", "full_space", "free_complex",
                                  "selective", "equal_work"), strict=True))
PRIMARY = ("cie_hard", "dbim")
METHODS = (*PRIMARY, "cie_soft")
GATE_METRICS = ("internal_L2", "held_mean")


def rel_error(prediction, truth):
    return float(np.linalg.norm(prediction-truth)/max(np.linalg.norm(truth), 1e-30))


def weighted_error(error, weights):
    return float(np.linalg.norm(error*np.sqrt(weights)))


def iou(pred, true):
    return float(np.count_nonzero(pred & true)/max(np.count_nonzero(pred | true), 1))


def derive_scores(chi, predicted, archive, reading, aperture):
    truth_contrast = archive["chi_true"]
    error = chi-truth_contrast
    support = archive["support_fraction"]
    strong = archive["strong_fraction"]
    clean = archive["Y_clean"]
    train_rx, train_tx = (archive[f"train_{aperture}_{key}"] for key in ("rx", "tx"))
    held_tx, held_rx = archive["held_source_tx"], archive["held_receiver_rx"]
    selection = {
        "seen_clean": np.ix_(train_rx, train_tx),
        "held_sources": np.ix_(train_rx, held_tx),
        "held_receivers": np.ix_(held_rx, train_tx),
        "held_both": np.ix_(held_rx, held_tx),
    }
    result = {label: rel_error(predicted[ids], clean[ids]) for label, ids in selection.items()}
    result["held_mean"] = .5*(result["held_sources"]+result["held_receivers"])
    result["phi0"] = rel_error(predicted[selection["seen_clean"]], reading)**2
    result["full_L2"] = rel_error(chi, truth_contrast)
    result["internal_L2"] = weighted_error(error, support)/weighted_error(truth_contrast, support)
    result["background_RMS"] = weighted_error(error, 1-support)/np.sqrt((1-support).sum())
    result["IoU_support"] = iou(chi >= .2, support >= .5)
    threshold = .5*truth_contrast.max()
    result["IoU_strong"] = iou(chi >= threshold, strong >= .5)
    for key in ("strong", "feature", "cavity", "annulus"):
        weights = archive[f"{key}_fraction"]
        total = weights.sum()
        result[f"{key}_mean"] = float(weights@chi/total) if total > 0 else None
        result[f"{key}_RMS"] = weighted_error(error, weights)/np.sqrt(total) if total > 0 else None
    return result


def cached_score(model, cache, archive, reading, aperture, candidate):
    key = candidate.tobytes()
    if key not in cache:
        ports, _, _ = model.forward(candidate)
        cache[key] = ports, derive_scores(candidate, ports, archive, reading, aperture)
    return cache[key]


def prefix_choice(arrays, cap):
    eligible = np.flatnonzero(arrays["audit_admissible"] & (arrays["audit_cpu_s"] <= cap))
    if not eligible.size:
        raise RuntimeError(f"No original audit within {cap}")
    return int(eligible[np.argmin(arrays["audit_misfit"][eligible])])


def read_run(stage, obs, method, arm):
    ident = f"{obs}__{method}__{arm}"
    root = stage/"runs"/ident
    ledger = json.loads(root.with_suffix(".json").read_text(encoding="utf-8"))
    return ident, ledger, np.load(root.with_suffix(".npz"), allow_pickle=False)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(stage, out, compact):
    manifest = json.loads((stage/"manifest.json").read_text(encoding="utf-8"))
    rows, images = [], {}
    for item in manifest["observations"]:
        observation, case, aperture = (item[k] for k in ("observation_id", "case", "aperture"))
        parent = manifest["specimen_family"][case]
        with np.load(stage/f"public/{observation}.npz", allow_pickle=False) as obs:
            reading = obs["Y"]
        with np.load(stage/f"private/{case}.npz", allow_pickle=False) as archive:
            physical = build_operator(item["n"], item["width"], item["k"], archive["source_angles"],
                                      archive["receivers_xy"], item["incident_scale"])
            train = np.ix_(archive[f"train_{aperture}_rx"], archive[f"train_{aperture}_tx"])
            cache = {}
            for method in METHODS:
                _, reference, dump = read_run(stage, observation, method, "selective")
                dump.close()
                images[f"{observation}__truth"] = archive["chi_true"]
                for arm in ARMS:
                    ident, ledger, arrays = read_run(stage, observation, method, arm)
                    with arrays:
                        shared = prefix_choice(arrays, ledger["cap_cpu_s"])
                        if shared != arrays["selected_audit_index"].item():
                            raise ValueError(f"{ident}: online selection changed on replay")
                        eps = 2e-10
                        actual_cap = min(reference["actual_cpu_s"], ledger["cap_cpu_s"])
                        selected = prefix_choice(arrays, actual_cap) if arm == "multistart" else shared
                        real_candidates = arrays["audited_chi"]
                        candidate = real_candidates[selected]
                        raw_idx = arrays["raw_index"].item()
                        coordinates, doses = arrays["chi"], arrays["dose"]
                        raw = coordinates[raw_idx].real
                        audits = arrays["audit_index"]
                        predicted, result = cached_score(physical, cache, archive, reading, aperture, candidate)
                        raw_prediction, raw_result = cached_score(physical, cache, archive, reading, aperture, raw)
                        if rel_error(predicted[train], arrays["audited_Y"][selected]) >= eps and np.any(candidate):
                            raise ValueError(f"{ident}: physical rerun differs from saved audit")
                        _, shared_result = cached_score(physical, cache, archive, reading, aperture,
                                                        real_candidates[shared])
                        if not np.isclose(result["phi0"], arrays["audit_misfit"][selected]**2, atol=eps, rtol=0):
                            raise ValueError(f"{ident}: original objective mismatch")
                        accepted_material = ((arrays["kind"] == "step") & arrays["accepted"]
                                             & (np.max(abs(coordinates), axis=1) > 1e-12))
                        first = np.flatnonzero(accepted_material)
                        if first.size:
                            first_trace = int(first[0])
                            first_cpu = float(arrays["cpu_s"][first_trace])
                            first_dose = float(doses[first_trace])
                        else:
                            first_trace, first_cpu, first_dose = None, None, None
                        trace_idx = audits[selected]
                        metadata = dict(ident=ident, observation=observation, case=case, parent=parent,
                                        aperture=aperture, arm=arm, method=method,
                                        cpu=ledger["actual_cpu_s"], wall=ledger["actual_wall_s"],
                                        cap=ledger["cap_cpu_s"], stop_reason=ledger["stop_reason"],
                                        available_audits=int(arrays["audit_admissible"].sum()),
                                        comparison_cap=actual_cap if arm == "multistart" else ledger["cap_cpu_s"],
                                        selected_audit=int(selected), common_cap_audit=int(shared),
                                        selected_time=float(arrays["audit_cpu_s"][selected]),
                                        selected_dose=float(doses[trace_idx]),
                                        selected_restart=int(arrays["restart"][trace_idx]),
                                        first_trace=first_trace, first_cpu=first_cpu, first_dose=first_dose,
                                        nonzero_pixels=int(np.count_nonzero(candidate)),
                                        max_contrast=float(candidate.max()), final_dose=float(doses[raw_idx]))
                        rows.append(dict(**metadata, **result,
                                         **{f"raw_{k}": v for k, v in raw_result.items()},
                                         **{f"shared_{k}": v for k, v in shared_result.items()}))
                        images[ident] = candidate
                        images[f"{ident}__raw"] = raw
                        if arm == "multistart":
                            images[f"{ident}__common"] = real_candidates[shared]
                        if compact:
                            keep = {k: arrays[k] for k in (
                                "audit_admissible", "audit_cpu_s", "audit_index", "audit_misfit",
                                "audit_slot", "audited_chi", "audited_Y", "cpu_s", "dose", "restart",
                                "kind", "accepted", "objective", "raw_index", "selected_audit_index",
                            )}
                            keep.update(chi_raw=coordinates[raw_idx], Y_raw_original=raw_prediction,
                                        Y_selected_original=predicted,
                                        original_eligible_at_matched_cap=selected, chi_selected=candidate)
                            np.savez_compressed(compact/f"{ident}.npz", **keep)
    np.savez_compressed(out/"maps_stage1.npz", **images)
    write_csv(out/"stage1_scores.csv", rows)
    return rows


def blind_gate(rows, shared_multistart=False):
    pairs = {(row["observation"], row["method"], row["arm"]): row for row in rows}
    result = {}
    for arm in (a for a in ARMS if a != "selective"):
        grouped = defaultdict(list)
        for row in rows:
            if row["arm"] != "selective":
                continue
            ref = pairs[row["observation"], row["method"], arm]
            prefix = "shared_" if shared_multistart and arm == "multistart" else ""
            paired = [1-row[key]/max(ref[prefix+key], 1e-12) for key in GATE_METRICS]
            grouped[row["parent"], row["method"]].append(paired)
        grouping = {key: np.mean(val, axis=0) for key, val in grouped.items()}
        parents = sorted({pair[0] for pair in grouping})
        primary_by_parent = {p: np.mean([grouping[p, method] for method in PRIMARY], axis=0) for p in parents}
        aggregate = np.asarray(list(primary_by_parent.values()))
        middle = np.median(aggregate, axis=0)
        paired_joint = np.count_nonzero(np.all(aggregate > 0, axis=1))
        method_median = {method: np.median([grouping[p, method] for p in parents], axis=0).tolist()
                         for method in METHODS}
        solver_bar = min(min(method_median[m]) for m in PRIMARY) >= -.05
        result[arm] = dict(paired_by_parent={k: v.tolist() for k, v in primary_by_parent.items()},
                           median=middle.tolist(), joint_positive_families=int(paired_joint),
                           median_by_method=method_median, passed=bool(
                               middle[0] >= .10 and middle[1] >= .05 and paired_joint >= 3 and solver_bar
                           ))
    return result


def microscopic_gate(stage):
    grouped = defaultdict(list)
    detail = []
    manifest = json.loads((stage/"manifest.json").read_text(encoding="utf-8"))
    for item in manifest["observations"]:
        obs = item["observation_id"]
        outcome = json.loads((stage/f"microscope/{obs}.json").read_text(encoding="utf-8"))
        counts = [outcome["hits"][MICROSCOPIC_NAMES[key]] for key in ARMS]
        if len(outcome["trajectories"]) != 25:
            raise ValueError(f"{obs}: lost starts")
        parent = manifest["specimen_family"][item["case"]]
        grouped[parent].append(counts)
        detail.append(dict(observation=obs, parent=parent, **dict(zip(ARMS, counts, strict=True))))
    by_parent = {k: np.mean(v, axis=0) for k, v in grouped.items()}
    average = np.mean(list(by_parent.values()), axis=0)/25
    decision = (average[3] >= average[0]+.12-1e-12
                and average[3] >= max(average[1], average[2], average[4])-1e-12
                and any(by_parent[k][3] >= by_parent[k][4]+3-1e-12
                        for k in ("closed_shell", "open_cavity")))
    return dict(arm_order=ARMS, detail=detail, counts_by_parent={k: v.tolist() for k, v in by_parent.items()},
                average_hit_rate=average.tolist(), passed=bool(decision))


def summarize(stage, out, rows):
    microscopy = microscopic_gate(stage)
    blind = blind_gate(rows)
    shared = blind_gate(rows, shared_multistart=True)
    vacuum = next(r for r in rows if r["observation"] == "closed_shell__full"
                  and r["method"] == "dbim" and r["arm"] == "selective")
    escape = vacuum["phi0"] <= .95 and vacuum["internal_L2"] <= .90 and vacuum["selected_restart"] == 0
    all_audited = all(r["available_audits"] > 0 for r in rows)
    tally = {a: int(sum(r["nonzero_pixels"] == 0 and r["arm"] == a for r in rows)) for a in ARMS}
    return dict(
        decision_candidate="GO" if microscopy["passed"] and all(item["passed"] for item in blind.values())
            and escape and all_audited else "NO-GO",
        gate_metrics=GATE_METRICS, microscopic_gate=microscopy, blind_gate=blind,
        blind_gate_with_common_cap_multistart=shared, paid_audits_present_in_all=all_audited,
        vacuum_actual_escape=escape, vacuum_full_closed_dbim=vacuum, vacuum_archive_counts=tally,
        n_parent_objects=5, n_observations=16, n_blind_trajectories=len(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compact", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    directory = args.out/"compact" if args.compact else None
    if directory is not None:
        directory.mkdir(exist_ok=True)
    result_rows = score(args.stage, args.out, directory)
    summary = summarize(args.stage, args.out, result_rows)
    (args.out/"stage1_gates.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
