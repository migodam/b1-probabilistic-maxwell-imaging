"""Recover original paid states excluded by the pre-record deadline race."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from run_inverse import atomic_npz, load_public, parse_json, run_arm

STATE_KEYS = ("chi", "d", "b_pred", "K_pred", "H_pred")
REPLAY_METRICS = ("objective", "data_objective", "raw_loss", "raw_relative_fit",
                  "current_residual", "port_equilibrium", "reciprocity",
                  "profile_projected_gradient", "projected_gradient_inf")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paid(row, receipt):
    cpu_cap = receipt["time_limit_cpu_seconds"]
    return row["wall_seconds"] < receipt["time_limit_wall_seconds"] and (
        cpu_cap is None or row["cpu_seconds"] < cpu_cap
    )


def compare(original, regenerated):
    if len(original) != len(regenerated):
        raise RuntimeError(f"Paid and regenerated path lengths differ: {len(original)}/{len(regenerated)}")
    maximum = {}
    for a, b in zip(original, regenerated):
        if a["iteration"] != b["iteration"]:
            raise RuntimeError("Candidate iteration numbers differ")
        for key in REPLAY_METRICS:
            u, v = a[key], b[key]
            if u is None and v is None:
                continue
            if u is None or v is None or not np.isclose(u, v, rtol=2e-8, atol=2e-12):
                raise RuntimeError(f"Nonreproducible {key} at iteration {a['iteration']}: {u}/{v}")
            maximum[key] = max(maximum.get(key, 0), abs(u - v))
    return maximum


def repair(path, public_dir, oracle_dir, evidence):
    with np.load(path, allow_pickle=False) as prior:
        receipt = parse_json(prior["receipt"])
        if receipt["selected"] is None or paid(receipt["selected"], receipt):
            return None
        arrays = {key: prior[key].copy() for key in prior.files if key != "receipt"}
    identity = receipt["resume_identity"]
    obs = receipt["observation_id"]
    public_path = public_dir / f"{obs}.npz"
    if digest(public_path) != identity[1]:
        raise RuntimeError(f"Observation hash changed for {obs}")
    public = load_public(public_path)
    d_oracle = None
    if receipt["arm"] == "oracle":
        oracle_path = oracle_dir / f"{obs}.npz"
        if digest(oracle_path) != identity[2]:
            raise RuntimeError(f"Oracle provenance changed for {obs}")
        with np.load(oracle_path, allow_pickle=False) as oracle:
            d_oracle = oracle["d_true"].copy()

    trajectory = receipt["trajectory"]
    legal = [row for row in trajectory if paid(row, receipt)]
    if not legal:
        raise RuntimeError(f"No eligible trajectory candidate {path}")
    recovered = min(legal, key=lambda row: row["objective"])
    prior_iterates = [row for row in legal if row["iteration"] <= recovered["iteration"]]
    replay, recovered_arrays = run_arm(
        public, receipt["arm"], receipt["options"], seconds=90,
        d_oracle=d_oracle, replay_stop_iteration=recovered["iteration"],
    )
    if (replay["selected"] is None or replay["selected"]["iteration"] != recovered["iteration"]
            or replay["stop_reason"] != "technical_replay_iteration"):
        raise RuntimeError(f"Replay selection disagrees with the original paid path for {path}")
    differences = compare(prior_iterates, replay["trajectory"])

    archived = evidence / "late-originals" / obs / path.name
    archived.parent.mkdir(exist_ok=True, parents=True)
    original_sha = digest(path)
    if not archived.exists():
        shutil.copyfile(path, archived)
    if digest(archived) != original_sha:
        raise RuntimeError(f"Archive did not retain source bytes for {path}")
    original_selected = receipt["selected"]
    record = dict(
        original_archive=str(archived.relative_to(evidence)),
        original_sha256=original_sha, observation_id=obs, arm=receipt["arm"],
        rejected_iterations=[row["iteration"] for row in trajectory if not paid(row, receipt)],
        original_late_selection=original_selected, recovered_eligible_selection=recovered,
        replay_path_iterations=len(prior_iterates), replay_max_metric_differences=differences,
        replay_wall_seconds=replay["wall_seconds"], replay_cpu_seconds=replay["cpu_seconds"],
        meaning="Regenerated array from deterministic replay to an originally paid iterate. Original candidate timestamp, entire original trajectory and half-budget arrays retained.",
    )
    receipt["timing_admission_repair"] = record
    receipt["selected"] = recovered
    arrays.update({key: recovered_arrays[key] for key in STATE_KEYS})
    atomic_npz(path, receipt=json.dumps(receipt, allow_nan=False), **arrays)
    return dict(record, corrected_sha256=digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--public-dir", type=Path, required=True)
    p.add_argument("--oracle-dir", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    args = p.parse_args()
    args.evidence.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    report_path = args.evidence / "correction_report.json"
    corrected = json.loads(report_path.read_text())["corrected"] if report_path.exists() else []
    for path in sorted(args.predictions.glob("*/*.npz")):
        record = repair(path, args.public_dir, args.oracle_dir, args.evidence)
        if record is not None:
            corrected.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
            report_path.write_text(json.dumps(dict(corrected=corrected), indent=2) + "\n")
    report_path.write_text(json.dumps(dict(corrected=corrected, audit_scan_wall_seconds=time.perf_counter() - started),
                                      indent=2) + "\n")
    print(f"{len(corrected)} late originally selected array(s) kept with repaired legal candidates")


if __name__ == "__main__":
    main()
