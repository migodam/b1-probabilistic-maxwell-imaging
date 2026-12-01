"""Summarize the frozen confirmation's absolute endpoints and paid selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from audit_sealed_track3 import _hash
from inputs_track3 import FRESH_IDS, FRESNEL_IDS, HERE, LARGE_IDS, tap


PANELS = {
    "history": tap.PAIRED_APERTURE_IDS,
    "austria": tap.AUSTRIA_IDS,
    "fresnel": FRESNEL_IDS,
    "large": LARGE_IDS,
    "fresh": FRESH_IDS,
}


def describe(values):
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if not len(values):
        return None
    low, middle, high = np.quantile(values, [.25, .5, .75])
    return dict(count=len(values), q25=float(low), median=float(middle), q75=float(high))


def row_summary(rows):
    passed = [row for row in rows if row["verification"] == "PASS"]
    snapshots = [row["selection"] for row in passed if "selection" in row]
    strict = [row["uncertainty_min_phi_gap_entire_pool_lower_bound"] for row in snapshots]
    archive = [row["uncertainty_min_phi_gap_archived_incumbents"] for row in snapshots]
    return dict(
        records=len(rows), independent_original_pass=len(passed),
        no_qualified_endpoint=sum(row["verification"] == "NO_QUALIFIED_ENDPOINT" for row in rows),
        verification_failure=sum(row["verification"] == "FAIL" for row in rows),
        method_errors=sum(row.get("case_status") == "error" for row in rows),
        max_original_relative_residual=max((row["state_relres"] for row in passed), default=None),
        absolute_phi=describe(row["objective"] for row in passed),
        absolute_training_misfit=describe(row["misfit"] for row in passed),
        selected_qualified_CPU_s=describe(row["selected_CPU_s"] for row in snapshots),
        actual_CPU_s=describe(row.get("recorded_CPU_s") for row in rows),
        actual_wall_s=describe(row.get("recorded_wall_s") for row in rows),
        sum_actual_CPU_s=sum(row.get("recorded_CPU_s", 0.) for row in rows),
        improvement_from_common_start=describe(row["phi_improvement_from_compensation"] for row in snapshots),
        absolute_runner_up_phi_gap=describe(row["runner_up_phi_gap"] for row in snapshots),
        selected_already_available_at={
            str(fraction): sum(row["selection"]["budget_fraction_selected_indices"][str(fraction)]
                               == row["selected_index"] for row in passed if "selection" in row)
            for fraction in (.5, .75, .9, .95)
        },
        candidate_qualifications_after_cpu_cutoff=sum(row["qualified_after_deadline"] for row in snapshots),
        positive_perturbation_margin_entire_pool=sum(value is not None and value > 0 for value in strict),
        evaluated_perturbation_margin_entire_pool=int(sum(value is not None for value in strict)),
        positive_perturbation_margin_original_incumbents=sum(value is not None and value > 0 for value in archive),
        evaluated_perturbation_margin_original_incumbents=int(sum(value is not None for value in archive)),
    )


def build(config_path, freeze_path, verification, results):
    config = json.loads(config_path.read_text())
    if config["freeze_sha256"] != _hash(freeze_path):
        raise ValueError("The frozen protocol changed")
    for relative, original in config["files"].items():
        if _hash(config_path.parent / relative) != original:
            raise ValueError(f"The frozen source changed: {relative}")
    methods = tuple(config["methods"])
    panels = {}
    total = expected_total = 0
    for name, ids in PANELS.items():
        result = results / f"confirm_{name}"
        summary = verification / f"confirm_{name}_public.json"
        expected = {(key, method) for key in ids for method in methods}
        expected_total += len(expected)
        info = dict(observation_views=len(ids), planned_runs=len(expected), verified_run_records=0)
        if not summary.is_file():
            panels[name] = dict(info, status="AWAITING_INDEPENDENT_REPLAY")
            continue
        audit = json.loads(summary.read_text())
        if audit["run_manifest_sha256"] != _hash(result / "RUN.json"):
            raise ValueError(f"The {name} manifest changed after independent replay")
        if audit["official_seal_sha256"] != _hash(result / "ONLINE_SEAL.json"):
            raise ValueError(f"The {name} seal changed after independent replay")
        records = audit["records"]
        observed = {(row["id"], row["method"]) for row in records}
        if len(observed) != len(records) or observed - expected:
            raise ValueError(f"The {name} audit has an unexpected record subset")
        status = audit["status"]
        total += len(records)
        info["verified_run_records"] = len(records)
        panels[name] = dict(
            info, status=status, missing=sorted(expected - observed),
            worker_python_io=audit["process_io"],
            all_methods=row_summary(records),
            methods={arm: row_summary([row for row in records if row["method"] == arm])
                     for arm in methods},
            audit_receipt_sha256=_hash(summary),
        )
    status = "IN_PROGRESS" if total < expected_total else "PASS" if all(
        row["status"] == "PASS" for row in panels.values()
    ) else "COMPLETE_WITH_EXCEPTIONS"
    return dict(status=status, planned_run_records=expected_total, verified_run_records=total,
                planned_observation_views=sum(map(len, PANELS.values())),
                statistical_unit="observational audit, not an independent-material analysis",
                candidate_set="original discrete TM candidates paid and qualified within the fixed CPU budget",
                perturbation_margin="real data uncertainty ball, fixed observed energy normalization; exact for saved "
                                    "incumbent predictions and conservative for other candidates by triangle inequality",
                protocol_sha256=_hash(freeze_path), configuration_sha256=_hash(config_path), panels=panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"STAGE2_CONFIG.json")
    parser.add_argument("--freeze", type=Path, default=HERE/"STAGE2_FROZEN_ZH.md")
    parser.add_argument("--verification", type=Path, default=HERE/"verification")
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--output", type=Path, default=HERE/"verification/confirm_independent_summary.json")
    args = parser.parse_args()
    cpu, wall = process_time(), perf_counter()
    found = build(args.config, args.freeze, args.verification, args.results)
    found.update(cpu_s=process_time()-cpu, wall_s=perf_counter()-wall)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=2, allow_nan=False) + "\n")
    print(found["status"], found["verified_run_records"], "of", found["planned_run_records"])


if __name__ == "__main__":
    main()
