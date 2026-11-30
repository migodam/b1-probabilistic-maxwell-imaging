"""Audit original-frequency training predictions at all saved network layers.

This independent diagnostic runs after the full prediction seal. Its timing is
recorded separately and is never used as the online deployment cost.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from baseline_eval import _check_pair, _file_record, SEAL_SCHEMA
from campaign_inputs import AUSTRIA_IDS, FRESNEL_2001_IDS, FRESNEL_2005_IDS, FRESNEL_2005_BALANCED_IDS
from cpu_reference import PhysicalAudit, Ports
from eval_inputs import ARRAY_NAMES, RANDOM_IDS, SUPPLEMENT_BUNDLE, load_public

LEARNED = ("iclm_vl", "vl_som_net", "unrolled_physics")
CASES = (*FRESNEL_2001_IDS, *FRESNEL_2005_IDS, *FRESNEL_2005_BALANCED_IDS,
         "r13_fresh_0006", "r14_new_0000", AUSTRIA_IDS[4],
         *(f"s2d_010__{array}" for array in ARRAY_NAMES), RANDOM_IDS[-1])


def report(args):
    data = json.loads(args.seal.read_text())
    if data["schema"] != SEAL_SCHEMA or data["public_manifest"] != _file_record(args.manifest):
        raise ValueError("Missing full public prediction seal")
    descriptors = {r["obs_key"]: r for r in json.loads(args.manifest.read_text())["observations"]}
    expected = {(key, arm) for key in descriptors for arm in data["arms"]}
    if {(r["obs_key"], r["arm"]) for r in data["files"]} != expected:
        raise ValueError("Incomplete seal")
    files = {(r["obs_key"], r["arm"]): r for r in data["files"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.csv")
    fieldnames = ("obs_key", "arm", "layer", "exact_relative_data", "max_state_relres",
                  "audit_wall_s", "green_fft", "lu", "physical_rhs", "status")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames)
        writer.writeheader()
        for key in CASES:
            case = load_public(key, args.bundle)
            for arm in LEARNED:
                row, info = _check_pair(args.predictions, key, arm, data["backend"], descriptors[key])
                if info != files[key, arm]:
                    raise ValueError(f"Saved layer trace is unsealed: {key}/{arm}")
                with np.load(args.predictions / info["prediction"]["name"], allow_pickle=False) as p:
                    phases = p["material_layers"].astype(np.float64)
                counts = Counter()
                green = case.green(0., counts)
                true_solution = PhysicalAudit(case, green, counts)
                ports = Ports(case, counts)
                for index, m in enumerate(phases):
                    started = perf_counter()
                    prior = counts.copy()
                    result = {"obs_key": key, "arm": arm, "layer": index}
                    try:
                        J, _ = true_solution.state(m)
                        rhs = m[:, None] * case.B
                        defect = J - m[:, None] * green.apply(J) - rhs
                        reference = np.linalg.norm(rhs, axis=0)
                        state = np.max(np.linalg.norm(defect, axis=0) / np.where(reference > 0, reference, 1.))
                        if not np.isfinite(state) or state > 5e-8:
                            raise ValueError(f"Original state residual {state:.6g}")
                        fit = np.linalg.norm(ports.apply(J) - case.Y) / np.linalg.norm(case.Y)
                        result.update(exact_relative_data=fit, max_state_relres=state, status="qualified")
                    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                        result.update(status=str(error))
                    change = counts - prior
                    result.update(audit_wall_s=perf_counter() - started,
                                  green_fft=sum(n for k, n in change.items() if k.endswith("_2D_transforms")),
                                  lu=change["LU"],
                                  physical_rhs=case.ns)
                    writer.writerow(result)
                stream.flush()
            print("LAYER_AUDIT", key, flush=True)
    temporary.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("PUBLIC_MANIFEST.json"))
    parser.add_argument("--bundle", type=Path, default=SUPPLEMENT_BUNDLE)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args())


if __name__ == "__main__":
    main()
