"""Seal completed predictions before opening ground truth or heldout scatter."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json

from run_track3 import ARMS, ROOT, choose_initials, load_contract, save_json

import numpy as np


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(runs, domains, out, observation_filter="", expected_steps=None):
    contract = load_contract()
    total_steps = expected_steps or sum(a["steps"] for a in contract["stages"])
    expected, files, missing, costs, flags = {}, {}, [], {}, []
    for domain in domains:
        folder = runs / domain
        expected[domain] = {}
        for p in sorted((ROOT / "data" / domain / "train").glob("*.npz")):
            if observation_filter not in p.stem:
                continue
            for initial in choose_initials(domain, p.stem, "all", contract):
                for arm in ARMS:
                    name = f"{p.stem}__{initial}__{arm}"
                    expected[domain][name] = (p.stem, initial, arm)
        if not expected[domain]:
            raise ValueError(f"No planned runs for {domain}/{observation_filter}")
        costs[domain] = {"planned": len(expected[domain]), "saved": 0, "fixed_budget": 0,
                         "wall_budget": 0, "failure_receipts": 0,
                         "sum_wall_s": 0., "sum_cpu_s": 0.}
        for name, (case, initial, arm) in expected[domain].items():
            path = folder / f"{name}.npz"
            fail = folder / f"{name}.failure.json"
            if fail.exists():
                files[str(fail.relative_to(runs))] = sha256(fail)
                attempt = json.loads(fail.read_text())
                costs[domain]["failure_receipts"] += 1
                for field in ("wall_s", "cpu_s"):
                    costs[domain][f"sum_{field}"] += attempt[field]
            if not path.exists() and not fail.exists():
                missing.append(str(path.relative_to(runs)))
                continue
            if not path.exists():
                continue
            files[str(path.relative_to(runs))] = sha256(path)
            with np.load(path, allow_pickle=False) as z:
                r = json.loads(str(z["receipt"]))
                mats = z["materials"]
                from_file = (r["case"], r["initial"], r["arm"])
                if (from_file != (case, initial, arm) or len(mats) != len(r["traces"]) or
                    not np.isfinite(mats).all() or not np.array_equal(mats[r["winner"]], z["material"]) or
                    mats.min() < -1e-12 or mats.max() > 20 + 1e-12):
                    flags.append(str(path.relative_to(runs)))
            costs[domain]["saved"] += 1
            for field in ("wall_s", "cpu_s"):
                costs[domain][f"sum_{field}"] += r[field]
            if r["steps"] == total_steps and r["status"] == "fixed_update_budget":
                costs[domain]["fixed_budget"] += 1
            elif r["status"] == "wall_budget":
                costs[domain]["wall_budget"] += 1
            else:
                flags.append(str(path.relative_to(runs)) + " contradictory status")
        for f in folder.glob("*"):
            name = f.name.removesuffix(".failure.json") if f.name.endswith(".failure.json") else f.stem
            if (f.suffix == ".npz" or f.name.endswith(".failure.json")) and name not in expected[domain]:
                flags.append(str(f.relative_to(runs)) + " unexpected")
    if missing or flags:
        raise ValueError(f"{len(missing)} runs still missing, {len(flags)} invalid: {missing[:4]} {flags[:4]}")
    source_files = ["contract.json", "subspaces.py", "run_track3.py", "model.py",
                    "vendor/reciprocity.py", "vendor/physics.py"]
    save_json(out, {
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "costs": costs,
        "observation_filter": observation_filter, "fixed_total_steps": total_steps,
        "solver_sources": {f: sha256(ROOT / f) for f in source_files},
        "scope": "Every planned arm must have an audited prediction or a recorded failure. Evaluation inputs remain unopened.",
    })
    return costs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--domain", choices=("all", "synthetic", "measured"), default="all")
    p.add_argument("--out", type=Path, default=ROOT / "PREDICTION_SEAL.json")
    p.add_argument("--only", default="", help="Restrict to a separately frozen sensitivity scope")
    p.add_argument("--total-steps", type=int, help="Total fixed updates for the separate replay")
    opts = p.parse_args()
    domains = ("synthetic", "measured") if opts.domain == "all" else (opts.domain,)
    print(json.dumps(seal(opts.runs, domains, opts.out, opts.only, opts.total_steps), indent=2))


if __name__ == "__main__":
    main()
