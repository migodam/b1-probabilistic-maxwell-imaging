"""Compare official timestamp corrections with each original online trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np

from replay import ROOT, REVIEW, archive, sha


def identify_receipt(source):
    with np.load(source, allow_pickle=False) as payload:
        return json.loads(payload["receipt"].item())


def read_late(root, paths):
    output = []
    for path in paths:
        source = root / path
        if not source.is_file():
            continue
        saved = identify_receipt(source)
        budget = saved["time_limit_wall_seconds"]
        late = [c for c in saved["trajectory"] if c["wall_seconds"] > budget]
        if not late:
            continue
        best_legal = min((c for c in saved["trajectory"] if c["wall_seconds"] <= budget),
                         key=lambda c: c["objective"], default=None)
        selected = saved["selected"]
        output.append(dict(path=path.as_posix(), original_sha256=sha(source),
                           late_selected=selected is not None and selected["wall_seconds"] > budget,
                           selected_iteration=selected["iteration"] if selected else None,
                           selected_wall_seconds=selected["wall_seconds"] if selected else None,
                           legal_best_iteration=best_legal["iteration"] if best_legal else None,
                           legal_best_wall=best_legal["wall_seconds"] if best_legal else None,
                           late_candidate_count=len(late),
                           max_lateness_seconds=max(c["wall_seconds"] - budget for c in late)))
    return output


def check_repair(original_path, repaired_path):
    original_arrays, repaired_arrays = (archive(path) for path in (original_path, repaired_path))
    original, repaired = (json.loads(a["receipt"].item()) for a in (original_arrays, repaired_arrays))
    legal = [x for x in original["trajectory"] if x["wall_seconds"] <= original["time_limit_wall_seconds"]]
    best = min(legal, key=lambda c: c["objective"], default=None)
    if repaired["selected"] != best:
        raise ValueError(f"repaired endpoint {repaired_path} differs from legal original best")
    if original["selected_half"] != repaired["selected_half"]:
        raise ValueError(f"repaired two-second selection metadata differs {repaired_path}")
    for key in (k for k in original_arrays if k.startswith("half_")):
        if not np.array_equal(original_arrays[key], repaired_arrays[key]):
            raise ValueError(f"repaired two-second raw array differs {repaired_path}/{key}")
    if repaired["resume_identity"] != original["resume_identity"]:
        raise ValueError(f"repaired data or timing identity differs {repaired_path}")
    return dict(repaired_sha256=sha(repaired_path), two_second_arrays_bitwise_equal=True,
                repaired_selected_iteration=best["iteration"] if best else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, action="append", default=[])
    parser.add_argument("--repaired", type=Path)
    args = parser.parse_args()
    original_folders = args.original or [ROOT / "predictions_core", ROOT / "predictions_native"]
    late = []
    for root in original_folders:
        paths = [p.relative_to(root) for p in sorted(root.glob("*/*.npz"))]
        issues = read_late(root, paths)
        for issue in issues:
            issue["folder"] = root.name
            path = Path(issue["path"])
            if issue["late_selected"] and args.repaired is not None and (args.repaired / path).is_file():
                issue["repair"] = check_repair(root / path, args.repaired / path)
            late.append(issue)
    receipt = dict(late_acceptances=sum(row["late_candidate_count"] for row in late),
                   selected_late=sum(row["late_selected"] for row in late),
                   repaired=sum("repair" in row for row in late),
                   max_lateness_seconds=max((row["max_lateness_seconds"] for row in late), default=0.),
                   cases=late)
    (REVIEW / "timing_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
