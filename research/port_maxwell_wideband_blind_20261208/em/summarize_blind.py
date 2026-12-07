"""Summarize closed and grid-qualified 3D comparisons by independent material."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from invert_blind import ARMS


METRICS = ("rel_l2", "rel_inside", "outside_rms", "volume_iou", "anisotropic_rms", "train_sigma",
           "h1_sigma", "h2_sigma", "h1_common_sigma", "h2_common_sigma", "elapsed_seconds")


def numeric_row(row):
    return {**row, **{key: float(row[key]) for key in METRICS},
            **{key: row[key] == "True" for key in ("both_held_grids_qualified", "both_passed", "both_common_passed")}}


def summarize(args):
    root = args.study
    qualifies = json.loads((root / "qualified/qualification.json").read_text())
    pairs, sources = {}, {}
    score_files = [*sorted((root / "scores").glob("*/per_case.csv")),
                   *sorted((root / "scores_refined").glob("*/per_case.csv"))]
    for path in score_files:
        with path.open(newline="") as stream:
            groups = {row["arm"]: numeric_row(row) for row in csv.DictReader(stream)}
        if set(groups) != set(ARMS):
            continue
        case = path.parent.name
        if qualifies[case]["qualified"] and all(row["both_held_grids_qualified"] for row in groups.values()):
            pairs[case] = groups
            sources[case] = str(path.relative_to(root))

    medians, contrasts = {}, {}
    if pairs:
        for arm in ARMS:
            rows = [pair[arm] for pair in pairs.values()]
            medians[arm] = {key: float(np.median([row[key] for row in rows])) for key in METRICS}
            medians[arm].update(dual_own_pass=sum(row["both_passed"] for row in rows),
                                dual_common_pass=sum(row["both_common_passed"] for row in rows))
        draw = np.random.default_rng(8104).integers(len(pairs), size=(10000, len(pairs)))
        for arm in ARMS[1:]:
            contrasts[arm] = {}
            for key in ("rel_l2", "volume_iou", "h1_sigma", "h2_sigma", "h1_common_sigma", "h2_common_sigma"):
                sign = -1 if key == "volume_iou" else 1
                differences = sign*np.array([pair[arm][key]-pair["full"][key] for pair in pairs.values()])
                contrasts[arm][key] = dict(full_better_count=int(np.sum(differences>0)),
                    median_advantage=float(np.median(differences)),
                    object_bootstrap_95_percent=np.quantile(np.median(differences[draw],axis=1), [.025,.975]).tolist())
    args.out.mkdir(parents=True, exist_ok=True)
    status = {case: {"acquisition_pass": entry["qualified"], "all_four_independent_replay_pass": case in pairs,
                     "source": sources.get(case)}
              for case, entry in qualifies.items()}
    (args.out / "summary.json").write_text(json.dumps(dict(status=status, eligible_count=len(pairs),
        medians=medians, full_against=contrasts), indent=2)+"\n")
    if pairs:
        rows = [row for lanes in pairs.values() for row in lanes.values()]
        with (args.out / "all_cases.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(status=status, eligible_count=len(pairs), medians=medians), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, required=True)
    summarize(parser.parse_args())
