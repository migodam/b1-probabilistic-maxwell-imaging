"""Merge the pre-specified voxel addendum with the sealed fresh endpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from inputs_track3 import FRESH_IDS
from seal_track3 import verify


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    o = p.parse_args()
    base = o.results
    main_run = base/"confirm_fresh"
    addendum = base/"fresh_attribution_voxel"
    main, supplement = verify(main_run), verify(addendum)
    score_main = rows(base/"confirm_score_fresh/scores.csv")
    score_more = rows(base/"score_fresh_attribution_voxel/scores.csv")
    check = []
    for route in ("d_margin","d_amplitude"):
        for oid in FRESH_IDS:
            with np.load(main_run/f"{oid}__{route}.npz",allow_pickle=False) as a, np.load(
                         addendum/f"{oid}__voxel.npz",allow_pickle=False) as b:
                same_m = bool(np.array_equal(a["material"],b["material"]))
                same_y = bool(np.array_equal(a["prediction"],b["prediction"]))
            row = json.loads((main_run/f"{oid}__{route}.json").read_text())
            geometry = row["stages"].get("local_rankings", [])
            accepted = [s["candidates"][s["accepted_index"]]["kind"] for s in geometry if "accepted_index" in s]
            check.append(dict(id=oid,method=route,same_material=same_m,same_online_ports=same_y,
                              accepted_edit_kinds=accepted))
    output = base/"analysis_fresh_attribution"
    output.mkdir(exist_ok=True)
    with (output/"combined_scores.csv").open("w",newline="") as w:
        scores = score_main+score_more
        fields = list(dict.fromkeys(k for r in scores for k in r))
        if len({(r["id"], r["method"]) for r in scores}) != len(scores):
            raise ValueError("Repeated score to be paired")
        writer = csv.DictWriter(w,fieldnames=fields)
        writer.writeheader()
        writer.writerows(scores)
    doc = dict(main_seal=main["manifest_sha256"],voxel_seal=supplement["manifest_sha256"],cases=check)
    (output/"endpoints_against_voxel.json").write_text(json.dumps(doc,indent=2)+"\n")


if __name__=="__main__":
    main()
