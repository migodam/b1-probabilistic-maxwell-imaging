"""Offline merge, grouped development and held-out ROC and phase summaries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]


def read_rows(out, split):
    with (out / f"{split}_offline_labels.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(out / f"{split}_scores.npz") as scores:
        by_id = {str(x): i for i, x in enumerate(scores["id"])}
        if len(by_id) != len(rows) or set(by_id) != {r["id"] for r in rows}:
            raise ValueError("Scores and labels do not have a one-to-one association.")
        for row in rows:
            for key in ("rho", "rho400", "rho460", "signal_ohm", "nonlocal_ohm", "d_m", "chi", "k400d"):
                row[key] = float(row[key])
            for key in ("warning", "hidden", "specimen"):
                row[key] = int(row[key])
            i = by_id[row["id"]]
            for key in ("score", "raw_task", "same_network", "fit_signal_ohm", "train_error_ohm", "reserved_error_ohm"):
                row[key] = float(scores[key][i])
            row["prototype"] = int(scores["prototype"][i])
    return rows


def vectors(rows, score="score"):
    return np.array([r["warning"] for r in rows], bool), np.array([r[score] for r in rows])


def performance(y, score, cutoff):
    warning = score >= cutoff
    tp = int(np.sum(warning & y))
    tn = int(np.sum(~warning & ~y))
    fp = int(np.sum(warning & ~y))
    fn = int(np.sum(~warning & y))
    tpr = tp / (tp+fn) if tp+fn else None
    tnr = tn / (tn+fp) if tn+fp else None
    ba = (tpr + tnr)/2 if tpr is not None and tnr is not None else None
    n = tp+fn
    auc = float((rankdata(score)[y].sum() - n*(n+1)/2)/(n*(tn+fp))) if n and tn+fp else None
    return dict(auc=auc, sensitivity=tpr, specificity=tnr, accuracy=(tp+tn)/len(y),
                balanced_accuracy=ba, tp=tp, tn=tn, fp=fp, fn=fn, count=len(y))


def choose_threshold(rows):
    y, s = vectors(rows)
    candidates = np.unique(s).tolist() + [float(np.nextafter(max(s), np.inf))]
    best = max((performance(y, s, t)["balanced_accuracy"], performance(y, s, t)["sensitivity"], t)
               for t in candidates)
    return float(best[-1])


def dev(out):
    rows = read_rows(out, "dev")
    groups = np.unique([r["group"] for r in rows])
    folds, held_rows, held_bits = [], [], []
    for f in range(4):
        keep = set(groups[f::4])
        allowed = [r for r in rows if r["group"] not in keep]
        held = [r for r in rows if r["group"] in keep]
        t = choose_threshold(allowed)
        y, s = vectors(held)
        folds.append(dict(threshold=t, held_groups=sorted(keep), **performance(y, s, t)))
        held_bits.extend((s >= t).astype(float))
        held_rows.extend(held)
    oy, _ = vectors(held_rows)
    oof = performance(oy, np.array(held_bits), .5)
    oof.pop("auc")  # Four different trained thresholds produced binary decisions.
    cutoff = choose_threshold(rows)
    receipt = dict(fixed_cutoff=cutoff, development_assemblies=len(groups), folds=folds,
                   out_of_fold_decisions=oof,
                   development_resubstitution=performance(*vectors(rows), cutoff))
    (out / "threshold_frozen.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt["out_of_fold_decisions"]), f"frozen cutoff={cutoff:.9g}", flush=True)


def quantiles(v):
    return [float(t) for t in np.quantile(v, (.1, .5, .9))]


def grouped_ci(rows, t, score="score", draws=2000):
    rng = np.random.default_rng(602842)
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    y = np.stack([vectors(block, score)[0] for block in groups.values()])
    s = np.stack([vectors(block, score)[1] for block in groups.values()])
    estimates = []
    for batch in rng.integers(len(y), size=(draws, len(y))):
        m = performance(y[batch].ravel(), s[batch].ravel(), t)
        estimates.append([m[k] for k in ("auc", "sensitivity", "specificity", "balanced_accuracy")])
    return {k: [float(v) for v in np.quantile(np.array(estimates)[:, j], (.025, .975))]
            for j, k in enumerate(("auc", "sensitivity", "specificity", "balanced_accuracy"))}


def roc_curve(y, s):
    order = np.argsort(-s, kind="stable")
    zz = y[order]
    cuts = np.r_[np.flatnonzero(np.diff(s[order])), len(order)-1]
    return np.column_stack((np.r_[0, np.cumsum(~zz)[cuts]/sum(~zz)],
                            np.r_[0, np.cumsum(zz)[cuts]/sum(zz)]))


def test(out):
    receipt = json.loads((out / "threshold_frozen.json").read_text())
    t = receipt["fixed_cutoff"]
    rows = read_rows(out, "test")
    decisions_path = out / "test_scores_decisions.npz"
    with np.load(decisions_path) as sealed:
        by_id = dict(zip(sealed["id"], sealed["warning"]))
        if sealed["cutoff"].item() != t or any(by_id[x["id"]] != (x["score"] >= t) for x in rows):
            raise ValueError("Offline score disagrees with the sealed prior decisions.")
    metrics = performance(*vectors(rows), t)
    cells = []
    for label in sorted({r["grade"] for r in rows}):
        case = [r for r in rows if r["grade"] == label]
        y, s = vectors(case)
        obs = performance(y, s, t)
        r0 = case[0]
        cell = dict(grade=label, kind=r0["kind"], hidden=r0["hidden"], d_m=r0["d_m"],
                    chi=r0["chi"], k400d=r0["k400d"], rho_p10_p50_p90=quantiles([r["rho"] for r in case]),
                    signal_p10_p50_p90_ohm=quantiles([r["signal_ohm"] for r in case]),
                    nonlocal_p10_p50_p90_ohm=quantiles([r["nonlocal_ohm"] for r in case]),
                    positive_fraction=float(y.mean()), predicted_fraction=float(np.mean(s>=t)), **obs)
        cells.append(cell)
    grade_root = {
        "hidden_plus_control": [r for r in rows if r["kind"] == "hidden"],
        "shell_plus_control": [r for r in rows if r["kind"] == "shell" or r["grade"] == "hidden_0"],
        "shell_only": [r for r in rows if r["kind"] == "shell"],
        "hidden_1_to_4_only": [r for r in rows if r["kind"] == "hidden" and r["hidden"] > 0],
    }
    baselines = {key: performance(*vectors(rows, key), t)["auc"] for key in ("raw_task", "same_network")}
    result = dict(assemblies=len({r["group"] for r in rows}), grade_rows=len(rows), threshold=t, **metrics,
                  bootstrap95=grouped_ci(rows, t), baselines_auc=baselines,
                  by_mechanism={k:performance(*vectors(v), t) for k,v in grade_root.items()},
                  grade=cells)
    result["passes_empirical_contract"] = bool(metrics["auc"]>=.85 and metrics["sensitivity"]>=.85
                                                and metrics["specificity"]>=.80)
    (out / "test_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "test_scored.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "test_roc.npz", **{
        name: roc_curve(*vectors(rows, name)) for name in ("score", "raw_task", "same_network")
    })
    print(json.dumps({k:result[k] for k in ("auc", "sensitivity", "specificity", "accuracy",
                                           "baselines_auc", "passes_empirical_contract")}), flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("phase", choices=("dev", "test"))
    c.add_argument("--out", type=Path, default=ROOT/"results")
    a = c.parse_args()
    (dev if a.phase == "dev" else test)(a.out)
