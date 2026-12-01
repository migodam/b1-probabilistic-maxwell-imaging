"""Score registered single-frequency trajectories after online inversion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure, label
from threadpoolctl import threadpool_limits

from data_replay import HERE, TM, WORK, read, write_manifest

sys.path.insert(0, str(TM))
from diagnose import l2, material_mean, rms, weighted_relative
from physics import CoarseTM
from specimens import CASES, OPPOSITE, PROBE, VIEWS


ITERATIVE = ("tsom", "csi", "cie_hard", "cie_soft", "dbim")
METHODS = ("born", *ITERATIVE, "joint_gn", "host_identity", "host_projected")
NULLS = ("strong_weak_null", "closed_shell_null")
PRIMARY = ("strong_weak", "closed_shell")
WEAK_NOMINAL = {"strong_weak": .4, "closed_shell": .6}
FOUR = generate_binary_structure(2, 1)
EIGHT = generate_binary_structure(2, 2)


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def first_matching(history, test, start=0, count=3):
    return next((i for i in range(start, len(history) - count + 1) if all(test(x) for x in
                 history[i:i + count])), None)


def prominence_path(history, truth, null=False):
    feature, ring = (truth[k] / truth[k].sum() for k in ("feature_fraction", "annulus_fraction"))
    reference = truth["parent_truth"] if null else truth["chi_true"]
    basis = feature - ring
    return (history @ basis) / (reference @ basis)


def path_events(values):
    appear = first_matching(values, lambda x: x >= .50, count=1)
    erased = first_matching(values, lambda x: x < .25, start=appear + 1) if appear is not None else None
    return appear, erased


def scan_ghosts(history, truth, nominal):
    """Track foreground components in the known control's air outside a one-pixel host halo."""
    side = int(np.sqrt(history.shape[1]))
    safe_air = ~binary_dilation(truth["strong_fraction"].reshape(side, side) > 0, structure=FOUR)
    cavity = truth["cavity_fraction"] + (truth["feature_fraction"] if "closed_shell" in nominal else 0)
    min_pixels = .5 * float(truth["feature_fraction"].sum())
    parent = nominal.removesuffix("_null")
    threshold = .5 * WEAK_NOMINAL[parent]
    records = []
    active = []
    for i in range(9, len(history)):
        foreground = (history[i].reshape(side, side) >= threshold) & safe_air
        regions, count = label(foreground, structure=EIGHT)
        sizes = np.bincount(regions.ravel(), minlength=count + 1)
        current = []
        for region in np.flatnonzero(sizes[1:] >= min_pixels) + 1:
            mask = regions.ravel() == region
            continuations = [row for row in active if np.count_nonzero(mask & row[0]) >=
                             .5 * min(sizes[region], row[0].sum())]
            start = min((row[1] for row in continuations), default=i)
            current.append((mask, start))
            ys, xs = np.unravel_index(np.flatnonzero(mask), regions.shape)
            if i - start + 1 >= 3 or i == len(history) - 1:
                records.append(dict(step=i, start=start, duration=i-start+1, pixels=int(sizes[region]),
                                    peak=float(history[i, mask].max()), centroid_row=float(ys.mean()),
                                    centroid_col=float(xs.mean()), cavity_area_fraction=float(np.sum(cavity[mask]) /
                                                             sizes[region]) if np.ndim(cavity) else 0.))
        active = current
    return records


def cavity_geometry(image, truth):
    side = int(np.sqrt(image.size))
    opens = image.reshape(side, side) <= .30
    comp, _ = label(opens, structure=FOUR)
    exterior_labels = set(comp[0]) | set(comp[-1]) | set(comp[:, 0]) | set(comp[:, -1])
    interior = [c for c in np.unique(comp) if c and c not in exterior_labels]
    cavity, wall = truth["cavity_fraction"], truth["strong_fraction"]
    component = comp.ravel()
    return dict(air_enclosed_fraction=max((float(cavity[component == c].sum() / cavity.sum()) for c in interior),
                                         default=0.) if cavity.sum() else None,
                air_exterior_fraction=float(cavity[np.isin(component, list(exterior_labels - {0}))].sum() /
                                            cavity.sum()) if cavity.sum() else None,
                wall_recovered_fraction=float(wall[image >= 2.].sum() / wall.sum()) if wall.sum() else None)


def exact_score(chi, truth, model, y, tx, rx, aperture):
    view = VIEWS[aperture]
    held_rx, held_tx = PROBE
    model_probe = CoarseTM(model.n, model.width, model.k, tx[held_tx], rx[held_rx])
    pred, current, field = model.forward(chi)
    probe, _, _ = model_probe.forward(chi)
    material = truth["chi_true"]
    background = np.maximum(1 - truth["support_fraction"], 0)
    if truth["cavity_fraction"].sum():
        background = np.maximum(background - truth["cavity_fraction"], 0)
    interior = truth["support_fraction"]
    air_error = rms(chi - material, truth["cavity_fraction"])
    row = dict(material_relative=l2(chi, material), material_support_rms=rms(chi - material, interior),
               feature_mean=material_mean(chi, truth["feature_fraction"]),
               feature_rms=rms(chi - material, truth["feature_fraction"]),
               strong_rms=rms(chi - material, truth["strong_fraction"]),
               background_rms=rms(chi - material, background), air_rms=air_error,
               air_fill_rms=rms(chi, truth["cavity_fraction"]),
               train_observed=l2(pred, y), train_clean=l2(pred, truth["Y_clean"][view]),
               held=l2(probe, truth["Y_clean"][PROBE]),
               state_rel=float(np.linalg.norm(field - model.incident - model.G(current)) /
                                   np.linalg.norm(model.incident)),
               field_support_relative=weighted_relative(field, truth["U_true"][:, view[1]], interior),
               **cavity_geometry(chi, truth))
    if aperture == "half":
        opposite_rx, opposite_tx = OPPOSITE
        model_opp = CoarseTM(model.n, model.width, model.k, tx[opposite_tx], rx[opposite_rx])
        opp, _, _ = model_opp.forward(chi)
        row["opposite"] = l2(opp, truth["Y_clean"][OPPOSITE])
    return row


def score_one(job):
    root, case, aperture = job
    with threadpool_limits(limits=1):
        return score_view(root, case, aperture)


def score_view(root, case, aperture):
    obs = f"{case}__{aperture}"
    truth = read(root / "data" / "private" / f"{case}.npz")
    fit = read(root / "data" / "public" / f"{obs}.npz")
    source, receiver = truth["source_angles"], truth["receivers_xy"]
    model = CoarseTM(int(fit["n"]), float(fit["width"]), float(fit["k"]), fit["tx_angles"], fit["rx_xy"])
    dbim_path = read(root / "runs" / f"{obs}__dbim.npz")
    budget = float(dbim_path["cpu_seconds"][-1]) + json.loads(str(dbim_path["run_metadata"]))["model_setup_cpu_s"]
    scores, traces, ghosts = [], [], []
    for method in METHODS:
        path = read(root / "runs" / f"{obs}__{method}.npz")
        meta = json.loads(str(path["run_metadata"]))
        paid = path["cpu_seconds"] + meta["model_setup_cpu_s"]
        common_idx = int(np.flatnonzero(paid <= budget + 1e-12)[-1]) if np.any(paid <= budget + 1e-12) else 0
        chi = path["chi"]
        wall = path["wall_seconds"] + meta["model_setup_wall_s"]
        is_null = case in NULLS
        is_weak = case.removesuffix("_null") in PRIMARY
        p = prominence_path(chi, truth, is_null) if is_weak else None
        key = dict(case=case, aperture=aperture, method=method)
        if is_weak:
            traces.extend(dict(**key, step=i, prominence=float(value), paid_cpu_s=float(t),
                               wall_s=float(wall[i])) for i, (value, t) in enumerate(zip(p, paid, strict=True)))
        measurements = {}
        end = len(chi) - 1
        for boundary, stop in (("common_cpu", common_idx), ("step_max", end)):
            if stop not in measurements:
                measurements[stop] = exact_score(chi[stop], truth, model, fit["Y"], source, receiver, aperture)
            row = dict(**key, boundary=boundary, stop_step=stop, budget_cpu_s=budget,
                       elapsed_cpu_s=float(paid[stop]), elapsed_wall_s=float(wall[stop]), **measurements[stop])
            if "cumulative_cost" in path:
                cols = [str(col) for col in path["cost_columns"]]
                row.update({k: int(v) for k, v in zip(cols, path["cumulative_cost"][stop], strict=True)})
            elif method == "dbim":
                row["forward_calls"] = int(path["dbim_trials"][:stop].sum())
            else:
                row["forward_calls"] = 0
            if is_weak:
                first, erased = path_events(p[:stop + 1])
                row.update(prominence=float(p[stop]), prominence_abs_err=float(abs(p[stop] - 1)),
                           appearance=first, erasure=erased)
            if is_null:
                ghosts_here = scan_ghosts(chi[:stop + 1], truth, case)
                ghosts.extend(dict(**key, boundary=boundary, **item) for item in ghosts_here)
                row.update(known_ghost_first=first_matching(p[:stop + 1], lambda x: x >= .50, start=1),
                           known_ghost_terminal=bool(p[stop] >= .50),
                           global_ghost_first=min((r["step"] for r in ghosts_here), default=None),
                           global_ghost_count=len(ghosts_here))
            scores.append(row)
    return scores, traces, ghosts


def verdict(scores):
    rows = {(r["case"], r["aperture"], r["method"], r["boundary"]): r for r in scores}
    outcome = dict(positives={}, negatives={})
    for case in PRIMARY:
        def get(method):
            return rows[case, "full", method, "common_cpu"]

        projected, identity = get("host_projected"), get("host_identity")
        best = min((get(m) for m in ITERATIVE), key=lambda r: r["prominence_abs_err"])
        selected = dict(prominence=.50 <= projected["prominence"] <= 1.50,
                        identity_improvement=identity["prominence_abs_err"] - projected["prominence_abs_err"] >= .10,
                        classical_improvement=best["prominence_abs_err"] - projected["prominence_abs_err"] >= .10,
                        persistent=projected["appearance"] is not None and projected["erasure"] is None,
                        held_noninferiority=projected["held"] <= identity["held"] + .05)
        if case == "closed_shell":
            selected.update(early=projected["appearance"] is not None and projected["appearance"] <= 15,
                            air_connected=projected["air_enclosed_fraction"] >= .50,
                            wall_recovered=projected["wall_recovered_fraction"] >= .50,
                            air_continuous=projected["air_rms"] <= max(.15, .9 * identity["air_rms"]))
        outcome["positives"][case] = dict(tests=selected, projected=projected, identity=identity, best_classical=best,
                                          pass_gate=all(selected.values()))
    for case in NULLS:
        for aperture in VIEWS:
            projected = [rows[case, aperture, "host_projected", b] for b in ("common_cpu", "step_max")]
            passed = all(r["known_ghost_first"] is None and not r["known_ghost_terminal"] and
                         r["global_ghost_first"] is None for r in projected)
            outcome["negatives"][f"{case}__{aperture}"] = dict(records=projected, pass_gate=passed)
    yes = all(row["pass_gate"] for subset in outcome.values() for row in subset.values())
    return dict(**outcome, gate="GO" if yes else "NO-GO", stage2_triggered=yes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORK / "single")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.root, c, a) for c in (*CASES, *NULLS) for a in VIEWS]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        tables = list(executor.map(score_one, jobs))
    scores, traces, ghosts = [[row for table in tables for row in table[i]] for i in range(3)]
    save_csv(args.out / "single_scores.csv", scores)
    save_csv(args.out / "single_prominence.csv", traces)
    save_csv(args.out / "single_false_components.csv", ghosts)
    write_manifest(args.out / "stage_gate.json", verdict(scores))


if __name__ == "__main__":
    main()
