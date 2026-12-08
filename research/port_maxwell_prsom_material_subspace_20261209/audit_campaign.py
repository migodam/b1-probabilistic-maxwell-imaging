"""Check the sealed endpoints, shared inputs, and reported held-wave scores."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import campaign as run
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual, expected):
    return np.isclose(actual, expected, rtol=5e-11, atol=3e-12)


def sigma_from_arrays(path, row):
    with np.load(path, allow_pickle=False) as data:
        if row["domain"].startswith("TM"):
            hold = data["h1_receivers"]
            candidates = (data["fit_common_physics_raw_target"][np.ix_(hold, hold)],
                          data["holdout_common_physics_raw_target"])
            return [float(np.sqrt(np.mean(abs(candidate-data[f"h{index}_observed"])**2)) /
                          data[f"h{index}_noise_rms"]) for index, candidate in enumerate(candidates, 1)]
        result = []
        for block in ("H1", "H2"):
            prefix = f"{block}_predicted_n"
            keys = sorted((k for k in data.files if k.startswith(prefix)), key=lambda k: int(k[len(prefix):]))
            error = data[keys[-1]] - data[f"{block}_observed"]
            result.append(float(np.sqrt(np.mean(abs(error)**2)) / 2e-4))
        return result


def fixed_set_check(out):
    """Use the archived 14³ Jacobian with a prescribed nonempty fixed set."""
    from scipy import sparse
    from audit_dual import dense_primal
    from material_subspace import woodbury_direction

    with np.load(out / "dual_audit/pec_voxel_14.npz", allow_pickle=False) as data:
        size = len(data["free"])
        at_bound = np.flatnonzero(data["anchor"].ravel()[data["free"]] == 0.)
        fixed = at_bound[np.linspace(0, len(at_bound)-1, 32, dtype=int)]
        keep = np.setdiff1d(np.arange(size), fixed)
        penalty = sparse.csr_matrix((data["prior_data"], data["prior_indices"], data["prior_indptr"]),
                                    shape=(size, size))[keep][:, keep]
        jacobian, gradient = data["J"][:, keep], data["prior_gradient"][keep]
        observation, shift = data["residual"], data["shift"][keep]
        rhs = -jacobian.T @ observation - gradient
        dual = woodbury_direction(jacobian, observation, gradient, penalty, shift)
        dense, _ = dense_primal(jacobian, penalty, shift, rhs)
        difference = float(np.linalg.norm(dual-dense) / np.linalg.norm(dense))
        run.write_arrays(out / "dual_audit/prescribed_fixed_set.npz", keep=keep, fixed=fixed,
                         woodbury=dual, primal_dense=dense)
    return {"fixed_voxels": len(fixed), "free_voxels": len(keep), "relative_direction_error": difference}


def verify(out):
    rows = read(out / "paired_results.json")
    reg = run.HERE / "observations.csv"
    with reg.open(newline="", encoding="utf-8") as f:
        cases = {row["object_id"] for row in csv.DictReader(f)}
    per_case = defaultdict(list)
    errors = []
    raw_count = histories = holdouts = 0
    for row in rows:
        tag = f'{row["mother"]}/{row["method"]}'
        per_case[row["mother"]].append(row)
        path = out / row["source_artifact"]
        if not path.is_file() or row.get("material_l2") is None:
            errors.append(f"{tag} has no complete fit and score")
            continue
        record = read(path.with_suffix(".json"))
        if record["budget_s"] != 20 or row["paid_candidate_s"] > 20.:
            errors.append(f"{tag} has a paid clock mismatch")
        tm = row["domain"].startswith("TM")
        time_key = "wall_seconds" if tm else "wall_s"
        audits = [step for step in record["history"] if "objective" in step and step[time_key] <= 20.]
        if not audits or not close(min(audits, key=lambda step: step["objective"])[time_key],
                                   row["paid_candidate_s"]):
            errors.append(f"{tag} did not seal the lowest paid full-wave objective")
        else:
            histories += 1
        with np.load(path, allow_pickle=False) as arrays:
            if not np.all(arrays["trace_material"][0] == 0.):
                errors.append(f"{tag} initial material differs from zero")
            if not close(float(arrays["trace_seconds"][-1]), row["paid_candidate_s"]):
                errors.append(f"{tag} saved material time differs from the sealed paid time")
        h1, h2 = sigma_from_arrays(out / row["holdout_artifact"], row)
        if not close(h1, row["h1_sigma"]) or not close(h2, row["h2_sigma"]):
            errors.append(f"{tag} has a raw held-wave score mismatch")
        else:
            holdouts += 1
    if set(per_case) != cases:
        errors.append("Observed case inventory is incomplete")
    for mother, arms in per_case.items():
        tm = arms[0]["domain"].startswith("TM")
        expected = set(run.BASELINES + run.PROPOSALS + (() if tm else run.VECTOR_ABLATION))
        if {row["method"] for row in arms} != expected or len(arms) != len(expected):
            errors.append(f"{mother} paired methods differ from the campaign")
        waves = []
        for row in arms:
            source = out / row["source_artifact"]
            if source.is_file():
                with np.load(source, allow_pickle=False) as data:
                    waves.append((data["observation"], data["sigma"]))
        if waves and all(np.array_equal(x, waves[0][0]) and np.array_equal(s, waves[0][1]) for x, s in waves):
            raw_count += 1
        else:
            errors.append(f"{mother} input waves or weights differ among arms")
    fixed = fixed_set_check(out)
    if fixed["relative_direction_error"] > 1e-8:
        errors.append("The exact dual failed the prescribed fixed-coordinate replay")
    info = {"cases": len(per_case), "arms": len(rows), "identical_raw_wave_cases": raw_count,
            "paid_objective_replays": histories, "held_wave_replays": holdouts,
            "restricted_woodbury": fixed, "errors": errors}
    run.write_json(out / "delivery_audit.json", info)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=run.OUT)
    verify(p.parse_args().out.resolve())


if __name__ == "__main__":
    main()
