"""Independent sealed material/port checks and object-resampled primary contrasts."""
import csv
import json
from collections import defaultdict
from math import isqrt, lcm
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARMS = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie")


def csv_rows(name):
    with (RES / name).open() as f:
        return list(csv.DictReader(f))


def material_metrics(m, truth, legacy):
    truth = np.asarray(truth, np.float64).ravel()
    n = isqrt(m.size)
    q = isqrt(truth.size)
    fine = lcm(n, q)
    grid = np.asarray(m, np.float64).reshape(n, n).repeat(fine//n, axis=0).repeat(fine//n, axis=1)
    est = grid.reshape(q, fine//q, q, fine//q).mean(axis=(1, 3)).ravel()
    residual = est - truth
    inside = truth > (.6 if legacy else .1*truth.max())
    cut = 1. if legacy else .5*truth.max()
    detected, support = est > cut, truth > cut
    norm = np.linalg.norm(truth)
    return dict(rel_l2=np.linalg.norm(residual)/norm, int_l2=np.linalg.norm(residual[inside])/np.linalg.norm(truth[inside]),
                bg_l2=np.linalg.norm(residual[~inside])/norm, iou=np.sum(detected & support)/np.sum(detected | support))


def paired(synthetic, stats, cfg):
    metrics = ("rel_l2", "int_l2", "bg_l2", "iou", "held_field_res")
    labels = ("dose_hard", "dose_soft", "visibility_lossless", "dose_visibility_interaction")
    observed = defaultdict(dict)
    for s in synthetic:
        if s["block"] == "primary":
            observed[(s["object_id"], s["observation_id"])][s["method"]] = s
    result = []
    for metric in metrics:
        by_object = defaultdict(list)
        for (obj, _), arms in observed.items():
            h, v, s, w = [float(arms[a][metric]) for a in ARMS]
            by_object[obj].append([v-h, w-s, s-h, w-s-v+h])
        matrix = np.stack([np.mean(by_object[obj], axis=0) for obj in sorted(by_object)])
        rng = np.random.default_rng(np.random.SeedSequence([cfg["physical_CI_seed"], len(matrix)]))
        inds = rng.integers(len(matrix), size=(cfg["physical_CI_resamples"], len(matrix)))
        ci = np.quantile(matrix[inds].mean(axis=1), [.025, .975], axis=0)
        for i, label in enumerate(labels):
            r = next(s for s in stats if s["group"] == "primary" and s["mode"] == "full" and
                     s["contrast_id"] == label and s["metric"] == metric)
            got = [matrix[:,i].mean(), np.median(matrix[:,i]), ci[0,i], ci[1,i]]
            expected = [float(r[k]) for k in ("mean_delta","median_delta","mean_CI_low","mean_CI_high")]
            result.append(float(np.max(np.abs(np.asarray(got)-expected))))
    return result


def main():
    cfg = json.loads((ROOT/"FROZEN_CONTRACT.json").read_text())
    selected = [s for s in csv_rows("SCORES.csv") if s["mode"] == "full" and s["method"] in ARMS]
    synthetic = [s for s in selected if s["group"] != "fresnel"]
    gaps = defaultdict(list)
    archive_file = ROOT/"sealed/archive_truth.npz"
    with np.load(archive_file) as archive:
        for s in synthetic:
            key = s["observation_id"]
            if s["block"] == "primary":
                with np.load(ROOT/"sealed/primary"/(s["object_id"]+".npz")) as z:
                    truth = z["material_coarse"]
            else:
                truth = archive[key]
            with np.load(ROOT/"production/predictions"/(key+"__"+s["method"]+".npz")) as z:
                m = z["material"]
            for field, value in material_metrics(m, truth, s["block"] in ("r13","r14")).items():
                gaps[field].append(abs(float(s[field])-value))
    offline = ROOT/"dispatch/fresnel_restore_verification/offline"
    manifest = json.loads((offline/"manifest.json").read_text())
    for s in selected:
        if s["group"] != "fresnel":
            continue
        key = s["observation_id"]
        masks = ("source",) if s["block"] == "fresnel_original" else ("source","receiver")
        with np.load(RES/"heldout_predictions"/s["held_prediction"]) as z:
            for split in masks:
                with np.load(offline/"splits"/manifest["files"][key][split]) as raw:
                    observed, mask = raw["Y"], raw["mask"]
                if s["block"] == "fresnel_original":
                    keep = z["source_reciprocal_mask"]
                    assert not (keep & ~mask).any()
                else:
                    keep = mask
                assert int(keep.sum()) == int(s["held_source_primary_channels" if split == "source" else "held_receiver_channels"])
                pred = z[split+"_pred"]
                norm = np.linalg.norm((pred-observed)[keep])/np.linalg.norm(observed[keep])
                field = "held_source_primary" if split == "source" else "held_receiver_res"
                gaps[field].append(abs(float(s[field])-norm))
    checks = paired(synthetic, csv_rows("PAIR_STATISTICS.csv"), cfg)
    out = dict(full_material_arrays=len(synthetic), stats_vectors=len(checks), stats_max_abs_error=max(checks),
               raw_array_checks={k:dict(count=len(v),max_absolute_difference=max(v)) for k,v in gaps.items()})
    target = ROOT/"audit/FINAL_CROSSCHECK.json"
    target.write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
