"""Check measured engineering receipts using saved training ports only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METHODS = ("rff", "dbim_tv", "soft_cie_900", "dbim")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def audit_arm(run, online, obs, method, prefixes):
    receipt_file = run / "lanes" / obs / f"{method}.json"
    info = read_json(receipt_file)
    with np.load(online / f"{obs}.npz", allow_pickle=False) as measured:
        mask = measured["train_mask"]
        goal = measured["y_train"]
        limits = [float(measured["chi_min"]), float(measured["chi_max"])]
    with np.load(receipt_file.with_suffix(".npz"), allow_pickle=False) as saved:
        mats = saved["mats"]
        prediction = saved["port_train"]
    if not (len(mats) == len(prediction) and limits == info["box"]):
        raise ValueError(f"Inconsistent sealed result size or material bounds: {receipt_file}")
    if mats.size and (not np.isfinite(mats).all() or mats.min() < limits[0] or mats.max() > limits[1]):
        raise ValueError(f"Saved material out of bounds: {receipt_file}")

    normalizer = float(np.vdot(goal, goal).real)
    last_wall = -1.0
    qualified, checked_index = [], set()
    peak_difference = 0.0
    for row in info["rows"]:
        wall = float(row["wall"])
        if wall < last_wall or (row["qualified"] and wall > info["budget"]):
            raise ValueError(f"Inconsistent completed wall clock: {receipt_file}")
        last_wall = wall
        if not row["qualified"]:
            continue
        qualified.append(row)
        index = row["array_index"]
        if index is None:
            continue
        if index in checked_index or prediction[index].shape != mask.shape:
            raise ValueError(f"Saved prediction index/shape mismatch: {receipt_file}")
        checked_index.add(index)
        if np.any(prediction[index][~mask] != 0):
            raise ValueError(f"Private port leaked into a fitting array: {receipt_file}")
        residual = (prediction[index] - goal)[mask]
        loss = 0.5 * float(np.vdot(residual, residual).real) / normalizer
        difference = abs(loss - row["loss"])
        if difference > 1e-12 * max(1.0, abs(loss)):
            raise ValueError(f"Saved objective disagrees with re-evaluated ports: {receipt_file}")
        peak_difference = max(peak_difference, difference)
    if len(qualified) != info["qualified"] or checked_index != set(range(len(mats))):
        raise ValueError(f"Sealed candidate count differs from the receipt: {receipt_file}")

    selected = {}
    for seconds in prefixes:
        if seconds > info["budget"]:
            continue
        eligible = [row for row in qualified if row["wall"] <= seconds]
        if eligible:
            best = min(eligible, key=lambda row: row["loss"])
            if best["array_index"] is None:
                raise ValueError(f"Best paid point is missing a replay array: {receipt_file}")
            selected[str(seconds)] = {key: best[key] for key in ("step", "wall", "loss", "array_index")}
        else:
            selected[str(seconds)] = None

    stats = info["stats"]
    counts = info["counts"]
    completed_updates = stats.get("updates")
    if completed_updates is None and method == "soft_cie_900":
        completed_updates = counts.get("current_PR_steps", 0)
    return dict(id=obs, method=method, n=info["n"], backend=info["physical_backend"],
                budget=info["budget"], max_steps=info["max_steps"],
                stop=stats.get("stop_reason", info["stop"]), wall=info["wall"], cpu=info["cpu"],
                qualified=info["qualified"], material_arrays=len(mats),
                max_replayed_loss_difference=peak_difference, native_updates=completed_updates,
                accepted_updates=stats.get("accepted_updates"),
                last_attempted_reported_step=max((row["step"] for row in info["rows"]), default=None),
                network_outer=sum(stage["outer"] for stage in stats.get("stages", [])) if method == "rff" else None,
                selected=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--online", type=Path, default=HERE / "data/online")
    parser.add_argument("--prefix", nargs="+", type=int, default=[10, 30, 60, 90, 120, 240])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seal = read_json(args.run / "seal.json")
    entries = [(row["id"], row["method"]) for row in seal["pairs"]]
    views = {view for view, _ in entries}
    if len(entries) != len(views)*len(METHODS) or set(entries) != {
        (view, method) for view in views for method in METHODS
    }:
        raise ValueError("Measured subpanel requires every requested observation/method pair")
    rows = [audit_arm(args.run, args.online, view, method, args.prefix) for view, method in entries]
    temporary = args.out.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(dict(run=str(args.run), fit_only=True, n_views=len(views),
                                        methods=METHODS, rows=rows), indent=2, allow_nan=False)+"\n")
    temporary.replace(args.out)
    print(f"Verified fit arrays and paid prefixes for {len(rows)} observation/method pairs.")


if __name__ == "__main__":
    main()
