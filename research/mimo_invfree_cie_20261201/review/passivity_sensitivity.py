"""Re-score A forecasts with nonpassive endpoints counted as unavailable."""
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

from gates import ARRAYS, LEVELS, OBJECTS, metric, rows, sanitize


HERE = Path(__file__).resolve().parent
THRESHOLD = 1 + 1e-9
ARMS = ("implicit", "implicit_gls")
FIELDS = ("whole", "inside", "background", "iou", "holdout_clean", "holdout_noisy", "holdout_innovation")


def main():
    raw = rows(HERE / "independent_metrics.csv")
    a_rows = [r for r in raw if r["method"] in ARMS]
    invalid = [r for r in a_rows if r["has_candidate"] == "True" and float(r["S_max_singular"]) > THRESHOLD]
    key = lambda row: (row["observation_id"], row["method"], float(row["budget_seconds"]))
    invalid_keys = {key(r) for r in invalid}
    altered = [r | {"has_candidate": "False"} if key(r) in invalid_keys else r for r in a_rows]
    paired = []
    for arm, budget, noise in product(ARMS, (2., 4.), LEVELS):
        observed = [r for r in a_rows if r["method"] == arm and float(r["budget_seconds"]) == budget
                    and int(r["noise_percent"]) == noise and r["object_id"] in OBJECTS and r["drift"] == "random"]
        changed = [r for r in altered if r["method"] == arm and float(r["budget_seconds"]) == budget
                   and int(r["noise_percent"]) == noise and r["object_id"] in OBJECTS and r["drift"] == "random"]
        if len(observed) != 24:
            raise RuntimeError(f"missing primary observation among A arms {arm}/{budget}/{noise}")
        output = dict(method=arm, budget_seconds=budget, noise_percent=noise,
                      flagged_observations=sum(key(r) in invalid_keys for r in observed),
                      independent_materials=len(OBJECTS))
        for label, dataset in (("original", observed), ("nonpassive_counted_as_failure", changed)):
            indexed = {(row["object_id"], int(row["r"])): row for row in dataset}
            output[label] = {f: median(mean(metric(indexed[obj, r], f) for r in ARRAYS)
                                       for obj in OBJECTS) for f in FIELDS}
        paired.append(output)
    native_invalid = [r for r in raw if r["method"].endswith("_native") and r["has_candidate"] == "True"
                      and float(r["S_max_singular"]) > THRESHOLD]
    artifact = dict(
        criterion="independent max singular value of S exceeds 1+1e-9",
        retained_basis="no candidate is replaced by an earlier iterate; all material pairs remain present",
        scored_as_failure="relative material and port errors +inf, IoU zero",
        influences_frozen_B_decision=False,
        four_second_count=sum(float(r["budget_seconds"]) == 4 for r in invalid),
        two_second_count=sum(float(r["budget_seconds"]) == 2 for r in invalid),
        all_flagged=[{k: r[k] for k in ("observation_id", "method", "budget_seconds", "S_max_singular")} for r in invalid],
        srap_by_budget_noise_and_arm=paired,
        additional_native_failures=[{k: r[k] for k in ("observation_id", "method", "budget_seconds", "S_max_singular")}
                                    | {"inside_if_nonpassive_inadmissible": "Infinity",
                                       "holdout_clean_if_nonpassive_inadmissible": "Infinity",
                                       "iou_if_nonpassive_inadmissible": 0.} for r in native_invalid],
    )
    result = HERE / "passivity_sensitivity.json"
    result.write_text(json.dumps(sanitize(artifact), indent=2, allow_nan=False) + "\n")
    print(artifact["four_second_count"], artifact["two_second_count"])


if __name__ == "__main__":
    main()
