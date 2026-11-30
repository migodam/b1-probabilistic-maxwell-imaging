"""Audit completed Track D contracts from saved observations, predictions, and scores."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
D1 = ROOT/"sub1_unified_operator"
D2 = ROOT/"sub2_interleaved_hardware"


def document(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def d1():
    ledger = table(D1/"OBSERVATION_LEDGER.csv")
    ids = {row["observation_id"] for row in ledger}
    specific = {row["canonical_id"] for row in ledger}
    assert len(ledger) == len(ids) == 332 and len(specific) == 260
    cohort = defaultdict(list)
    for row in ledger:
        for group in row["groups"].split(";"):
            cohort[group].append(row)
    materials = {row["object_id"] for row in cohort["native96"]}
    assert len(materials) == 96 and len(cohort["native96"]) == 120
    assert len(cohort["Austria6"]) == 6 and len(cohort["noise_all"]) == 16
    assert len(cohort["Fresnel_all"]) == 22 and len(cohort["Fresnel_2001_balanced"]) == 4
    assert sorted(len(cohort[group]) for group in ("SRAP_pw360","SRAP_pw180","SRAP_pw120","SRAP_ls_arc",
                                                     "SRAP_ls_line_opposite","SRAP_ls_line_same")) == [6,6,6,6,24,24]
    results = table(D1/"results/SCORES.csv")
    assert len(results) == 996
    grouped = defaultdict(set)
    for row in results:
        grouped[row["arm"]].add(row["observation_id"])
    assert len(grouped) == 3 and all(s == ids for s in grouped.values())
    pred = D1/"predictions_cuda"
    for key in specific:
        for arm in ("continuous", "zero"):
            stem = f"{key}__{arm}"
            receipt = document(pred/f"{stem}.json")
            assert receipt["status"] == "SEALED" and receipt["obs_key"] == key and receipt["arm"] == arm
            with np.load(pred/f"{stem}.npz", allow_pickle=False) as data:
                assert all(np.isfinite(data[m]).all() for m in data.files)
    cover = document(D1/"results/PAIRED.json")["coverage"]
    assert cover["new_predictions"] == 520 and not cover["failed_scoring"] and cover["history_predictions"] == 260
    return dict(ids=len(ids), physical_observations=len(specific), online_new=cover["new_predictions"],
                independent_materials=len(materials), archived_reference=cover["history_predictions"], scores=len(results))


def d2_scalar():
    out = D2/"synthetic/run"
    design = document(out/"GEOMETRY.json")
    conditions = document(out/"MANIFEST.json")["rows"]
    scores = table(out/"METRICS.csv")
    assert len(conditions) == 39 and len({row["object"] for row in conditions}) == 13
    assert Counter(r["object"] for r in conditions).most_common()[-1][1] == 3
    assert Counter((int(r["cap"]),r["version"]) for r in scores) == {(100,"raw"):1568,(500,"raw"):48,(500,"light"):48}
    fitted = set()
    for row in scores:
        key = (row["id"], row["method"], row["cap"], row["version"])
        assert key not in fitted
        fitted.add(key)
        assert all(np.isfinite(float(row[k])) for k in ("l2", "inside", "background", "iou", "heldout", "heldout_clean"))
        if row["version"] == "raw":
            name = row["id"] if row["method"] == "nie" else f"{row['id']}__released_nosource_dual_global__zero"
            p = out/f"predictions_{row['cap']}"/row["method"]/f"{name}.npz"
            assert p.with_suffix(".json").is_file()
            with np.load(p, allow_pickle=False) as saved:
                assert saved["material"].size == 1024 and np.isfinite(saved["material"]).all()
    readouts, physical = 0, 0
    for row in conditions:
        assert row["M"] == 64 and row["sum_coefficient_energy"] == 1.
        for obs in row["observations"]:
            saved = out/"source_arrays/data/public"/f"{obs['id']}.npz"
            with np.load(saved, allow_pickle=False) as d:
                assert set(d.files) == {"E","S","centers","k","radius","Y","case_json"}
                assert d["Y"].shape == (8,8) and d["E"].shape == (1024,8) and d["S"].shape == (8,1024)
                assert np.isfinite(d["Y"]).all()
            g = design["bands"]["6"][obs["layout"]]
            keys = {(tuple(tx), tuple(rx)) for tx in g["tx_m"] for rx in g["rx_m"]}
            unordered = {tuple(sorted(pair)) for pair in keys}
            assert len(unordered) == len(keys) == g["M"] == 64
            assert g["duplicate_orientations"] == 0 and abs(g["power"]-1) < 1e-12
            assert abs(g["absolute_sigma"]*obs["nominal_noise_pct"]/10-obs["absolute_sigma"]) < 1e-16
            readouts += len(unordered)
            physical += 1
    assert physical == 784 and readouts == 64*784
    return dict(material_conditions=len(conditions), public_observations=physical, raw_endpoints=1616,
                individually_checked_unique_readouts=readouts, rows=len(scores))


def d2_fresnel():
    lab = D2/"fresnel"
    cases = document(lab/"CASES_AND_MASKS.json")
    assert len(cases) == 68 and len({r["cluster"] for r in cases}) == 6
    assert Counter((r["year"],r["tier"]) for r in cases) == {("2001","primary"):24,("2005","primary"):27,
                                                           ("2005","model_mismatch"):17}
    for case in cases:
        name = case["case"]
        groups = ("continuous", "interleaved", "double", "source_only", "receiver_only")
        with np.load(lab/"held_fields"/f"{name}.npz", allow_pickle=False) as saved:
            seen = saved["observed"]
            keys = saved["keys"]
            edge = {}
            for group in groups:
                m = saved[group]
                assert m.shape == seen.shape and not np.any(m & ~seen)
                edge[group] = set(keys[m].tolist())
                assert len(edge[group]) == int(m.sum())
            assert len(edge["continuous"]) == len(edge["interleaved"])
            held = set().union(*(edge[g] for g in groups[2:]))
            assert len(held) == sum(len(edge[g]) for g in groups[2:])
            assert not held & (edge["continuous"] | edge["interleaved"])
            assert len(edge["double"]) == case["hold_counts"]["double"] and case["double_endpoint_train_intersection_count"] == 0
        for layout in groups[:2]:
            for method in ("soft_cie", "hard_cie", "nie", "som"):
                with np.load(lab/"runs"/f"{name}__{layout}__{method}.npz", allow_pickle=False) as data:
                    for field in ("m_raw", "m_light"):
                        assert data[field].size == case["side"]**2 and np.isfinite(data[field]).all()
    scores = table(lab/"PAIRED_SWEEP_SCORES.csv")
    assert len(scores) == 3264 and all(np.isfinite(float(x["delta"])) for x in scores)
    with (lab/"long30/PAIRED_SWEEP_SCORES.csv").open(newline="") as file:
        long = list(csv.DictReader(file))
    assert len({r["case"] for r in long}) == 8 and len(long) == 8*4*2*3*2
    assert all(np.isfinite(float(x["delta"])) for x in long)
    return dict(cases=len(cases), runs=len(cases)*8, finite_score_pairs=len(scores), long_pairs=len(long),
                measurement_levels_equal=True, three_common_heldout_edge_groups=True)


def d2_vector():
    d = D2/"vector"
    rows = table(d/"OBSERVATION_LEDGER.csv")
    assert len(rows) == 48 and len({r["parent_material"] for r in rows}) == 12
    assert all(int(r["physical_space_edges"]) == 128 and int(r["polarized_readouts"]) == 512 for r in rows)
    has = {r["observation_id"] for r in rows}
    assert all((d/"online"/f"{key}.npz").is_file() and (d/"evaluation"/f"{key}.npz").is_file() for key in has)
    scores = table(d/"evaluation/objects.csv")
    assert len(scores) == 48
    assert all(int(r["accepted_steps"]) == 32 and np.isfinite(float(r["half_iou"])) for r in scores)
    return dict(synthetic_materials=12, reconstructions=len(has), spatial_edges_each=128,
                unique_polarized_readouts_each=512, snapshots=len(list((d/"figures").glob("*_material.png"))))


def main():
    output = dict(D1=d1(), D2_scalar=d2_scalar(), D2_fresnel=d2_fresnel(), D2_vector=d2_vector())
    for report in (D1/"REPORT_D1_ZH.md", D2/"REPORT_D2_ZH.md", ROOT/"REPRODUCE_ZH.md",ROOT/"ASTRA_FINAL_ZH.md"):
        assert report.stat().st_size > 2000
    assert len(table(ROOT/"registry/OBSERVATIONS.csv")) == 1300
    (ROOT/"DELIVERY_AUDIT.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
