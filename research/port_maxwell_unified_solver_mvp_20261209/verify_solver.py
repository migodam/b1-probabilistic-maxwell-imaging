"""Recompute the training and held-wave audits from the preserved arrays."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from score_solver import ROOT, OUT
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "port_maxwell_prsom_material_subspace_20261209"))
from campaign import tm, vector_id, vector


PARENT = ROOT / ".artifacts/port_maxwell_prsom_material_subspace_20261209"
EPS = 2e-9


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def close(a, b):
    return np.allclose(a, b, rtol=EPS, atol=EPS)


def parent_observation(row):
    if row["domain"].startswith("TM"):
        family = "classic" if row["domain"] == "TM Classic" else "strong"
        packet_stem = Path(row["record_artifact"]).stem.rsplit("__oracle__", 1)[0]
        path = PARENT / "tm" / "online" / family / f"{packet_stem}__oracle__dbim.npz"
    else:
        path = PARENT / "vector_online" / (vector_id(row["mother"], "dbim") + ".npz")
    with np.load(path, allow_pickle=False) as data:
        return data["observation"], data["sigma"]


def rms_sigma(pred, observed, sigma):
    residual = (pred - observed) / sigma
    return float(np.linalg.norm(residual.ravel()) / np.sqrt(residual.size))


def verify_heldout(row):
    with np.load(ROOT / row["holdout_artifact"], allow_pickle=False) as a:
        if row["domain"].startswith("TM"):
            ports = np.ix_(tm.HOLD, tm.HOLD)
            h1 = rms_sigma(a["fit_common_physics_raw_target"][ports], a["h1_observed"], a["h1_noise_rms"])
            h2 = rms_sigma(a["holdout_common_physics_raw_target"], a["h2_observed"], a["h2_noise_rms"])
        else:
            grid = row["score_grid_high"]
            h1 = rms_sigma(a[f"H1_predicted_n{grid}"], a["H1_observed"], 2e-4)
            h2 = rms_sigma(a[f"H2_predicted_n{grid}"], a["H2_observed"], 2e-4)
        return h1, h2


def replay(path):
    rows = json.loads((path / "solver_results.json").read_text())
    errors, counts = [], Counter()
    observations, prefixes = {}, defaultdict(dict)
    expected = {("TM Classic", 32): 4, ("TM Strong", 32): 5, ("TE", 64): 6,
                ("3D PEC", 14): 6, ("3D PEC", 20): 6}
    group_counts = defaultdict(set)
    noise_counts = defaultdict(set)
    forced = "zero_loose zero_tight2 zero_tight3 zero_tight4 zero_woodbury classic pf adaptive".split()
    envelope = (12., 20.)
    for row in rows:
        domain, grid, budget, method = (row[k] for k in ("domain", "grid", "budget_s", "method"))
        name = "/".join((domain, str(grid), row["mother"], row["variant"], method))
        record = json.loads((ROOT / row["record_artifact"]).read_text())

        def audit(condition, reason):
            if not condition:
                errors.append(f"{name} {reason}")

        observations_key = domain, row["mother"], row["noise_lane"]
        packet_path = path / record["training_packet"]
        if observations_key not in observations:
            packet = load(packet_path)
            old_wave, old_sigma = parent_observation(row)
            audit(np.array_equal(packet["original"], old_wave), "parent archived original wave differs")
            if row["noise_lane"] == "native":
                audit(np.array_equal(packet["wave"], old_wave), "main raw data differs")
                audit(np.all(packet["sigma"] == np.asarray(old_sigma).ravel()[0]), "main sigma differs")
            else:
                scale = float(packet["sigma"].ravel()[0]) - float(np.asarray(old_sigma).ravel()[0])
                direction = packet["archived_unit_noise"].reshape(packet["wave"].shape)
                audit(np.allclose(old_wave + scale * direction, packet["wave"], rtol=0., atol=2e-15),
                      "noise direction replay differs")
            observations[observations_key] = (packet_path, packet["wave"], packet["sigma"])
        observed_path, observed, sigma = observations[observations_key]
        audit(packet_path == observed_path, "pair reads a different packet")
        audit(budget in envelope, "unexpected budget")
        audit(record["cutoff_is_parent_trace_prefix"], "missing actual cutoff prefix")
        trace = record["history"]
        paid = [t for t in trace if "objective" in t and not t.get("late", False)]
        stamp = "wall_seconds" if domain.startswith("TM") else "wall_s"
        audit(all(t[stamp] <= budget for t in paid), "original waves after cutoff")
        head = row["variant"].rsplit("/", 1)[0]
        prefixes[head, domain, row["mother"], method][budget] = record
        for step in record["linear_trace"]:
            if step["status"] == "completed":
                counts["paid_linear_steps"] += 1
                audit(step["started_s"] <= step["finished_s"] <= budget, "linear step over cutoff")
                if step["linear_method"] == "woodbury":
                    audit(step["real_rows"] == 156, "reciprocal Woodbury did not use 156 real rows")
        if row["variant"].startswith("main"):
            group_counts[domain, grid, budget, method].add(row["mother"])
        else:
            noise_counts[domain, grid, budget, row["noise_lane"], method].add(row["mother"])
        if not row["candidate_artifact"]:
            audit(not paid, "lost a paid original-wave candidate")
            counts["no_candidate"] += 1
            continue
        audit(bool(paid) and row["paid_candidate_s"] <= budget, "candidate without eligible paid audit")
        chosen = min(paid, key=lambda e: (e["objective"], e[stamp]))
        audit(close(chosen["objective"], row["train_objective"]) and close(chosen[stamp], row["paid_candidate_s"]),
              "selected candidate is not the paid training minimizer")
        with np.load(ROOT / row["candidate_artifact"], allow_pickle=False) as a:
            audit(bool(np.all(a["sigma"] == sigma)), "endpoint sigma differs")
            audit(close(rms_sigma(a["train_wave"], observed, sigma), row["train_rms_sigma"]), "training RMS differs")
        if domain.startswith("TM"):
            audit(record["masked_wave_closure_pass"], "original TM closure did not pass")
        if row["holdout_artifact"]:
            h1, h2 = verify_heldout(row)
            audit(close(h1, row["h1_sigma"]) and close(h2, row["h2_sigma"]), "blind wave replay differs")
            counts["independent_holdouts_reproduced"] += 1
        counts["paid_selection_reproduced"] += 1

    for (domain, grid), n in expected.items():
        methods = forced + (["zero_jacobi_loose"] if domain.startswith("TM") else [])
        for budget in envelope:
            for method in methods:
                observed = len(group_counts[domain, grid, budget, method])
                if observed != n:
                    errors.append(f"{domain} {grid} {budget:g}s {method}: expected {n}, found {observed}")
            for noise in ("mid", "high"):
                for method in ("zero_tight4", "classic", "pf", "pf_gated"):
                    observed = len(noise_counts[domain, grid, budget, noise, method])
                    if observed != n:
                        errors.append(f"{domain} {grid} {budget:g}s {noise} {method}: expected {n}, found {observed}")
    for key, levels in prefixes.items():
        if set(levels) != set(envelope):
            errors.append(f"{key} missing actual 12/20 prefix")
            continue
        a, b = levels[12.], levels[20.]
        if (a["parent_measured_wall_s"] != b["parent_measured_wall_s"]
                or a["parent_measured_cpu_s"] != b["parent_measured_cpu_s"]
                or a["training_packet"] != b["training_packet"]):
            errors.append(f"{key} prefix has different parent run")
        if a.get("train_objective") is not None and (b.get("train_objective") is None
                                                     or b["train_objective"] > a["train_objective"]):
            errors.append(f"{key} later prefix lost the earlier incumbent")

    details = {"endpoint_rows": len(rows), "verified_prefix_pairs": len(prefixes),
               "verified_wave_objects_noise_lanes": len(observations), **counts, "errors": errors}
    (path / "delivery_audit.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    replay(parser.parse_args().out)

