"""Offline current-space and coarse B2/B3 trajectory audit."""
from run_track3 import ROOT, load_contract, save_json
from model import Acquisition, DiskPhysics
from subspaces import ThreeSpace, grow_spans, relative, relative_defect, skew
from seal_runs import sha256

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", type=Path, default=ROOT / "PREDICTION_SEAL.json")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    opts = p.parse_args()
    c = load_contract()
    files = json.loads(opts.seal.read_text())["files"]
    domains = {k.split("/", 1)[0] for k in files}
    allowed = [p for d in domains for p in (opts.runs / d).glob("*__B[23].npz")]
    for path in allowed:
        if files.get(str(path.relative_to(opts.runs))) != sha256(path):
            raise ValueError(f"Unsealed result {path.name}")
    pair_audit = []
    for left in sorted(p for p in allowed if p.name.endswith("__B2.npz")):
        right = left.with_name(left.name.removesuffix("B2.npz") + "B3.npz")
        if not right.exists():
            continue
        with np.load(left) as z2, np.load(right) as z3:
            r2, r3 = [json.loads(str(z["receipt"])) for z in (z2, z3)]
            m2, m3 = [z["materials"] for z in (z2, z3)]
        k = sum(1 for a, b in zip(r2["traces"], r3["traces"])
                if a["step"] == b["step"] and a["mf"] <= 5)
        locked = [a["aux_reciprocity"] for r in (r2, r3) for a in r["traces"]
                  if a["mf"] in (3, 5) or (a["mf"] == 10 and r["arm"] == "B2")]
        unlocked = [a["aux_reciprocity"] for a in r3["traces"] if a["mf"] == 10]
        pair_audit.append({
            "case": r2["case"], "domain": r2["domain"], "initial": r2["initial"],
            "coarse_audits_identical_steps": k,
            "coarse_trajectory_relative_material_delta": relative(m2[:k] - m3[:k], m2[:k]),
            "maximum_aux_locked_reciprocity": max(locked) if locked else None,
            "maximum_B3_fine_reciprocity": max(unlocked) if unlocked else None,
            "B3_fine_entry_shift": next((x["entry_transport_relative_l2"] for x in r3["stages"]
                                         if x["mf"] == 10), None),
            "both_complete": r2["status"] == "fixed_update_budget" == r3["status"],
        })
    opts.out.mkdir(parents=True, exist_ok=True)
    save_json(opts.out / "coarse_pair_checks.json", pair_audit)
    if not any(k.startswith("synthetic/") for k in files):
        return

    rows = []
    train_dir = ROOT / "data/synthetic/train"
    for path in sorted(train_dir.glob("*.npz")):
        a = Acquisition.training(path)
        with np.load(train_dir.parent / "eval" / path.name, allow_pickle=False) as z:
            truth = np.ravel(z["truth"])
        phys = DiskPhysics(a.shape, a.kdx, c)
        J = phys.current(truth, a.B)
        ts = ThreeSpace(a.S, a.B)
        previous = (None, None)
        for mf in c["audit_fourier_radii"]:
            p0, p1 = grow_spans(a.shape, mf, ts, c["basis_relative_tolerance"], previous)
            if mf != 4:
                previous = (p0, p1)
            for method, p in (("pure_Fourier", p0.fourier), ("B0", p0), ("B1", p1)):
                kept = p(J)
                rows.append({
                    "case": path.stem, "s": a.B.shape[1], "mf": mf, "space": method,
                    "relative_truncation": relative(J - kept, J),
                    "relative_skew_of_omitted": relative(skew((J - kept).T @ a.B), J.T @ a.B),
                    "relative_skew_of_kept": relative_defect(kept, a.B),
                })
    with (opts.out / "true_current_truncation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
