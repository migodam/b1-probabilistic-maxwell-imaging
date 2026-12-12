"""Offline only. All four fit arrays and wave predictions precede any vault access."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_BASE = ROOT / ".artifacts" / HERE.parent.name / "fresnel"
DEFAULT_VAULT = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207"
sys.path.insert(0, str(ROOT / "research/port_maxwell_full_audit_remediation_20261211"))
from d_fresnel_audit import (GROUPS, FRAMES, TARGETS, geometry_scores, nominal_fraction,
                             raw_target, scores_by_group, read_json, read_npz, expected_design)

T = ("target-01", "target-03")
ARMS = ("C", "B")
VIEW = "iop_processed"


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_all(base):
    batch = read_json(base / "all_sealed.json")
    assert len(batch["entries"]) == 4
    for target in T:
        for arm in ARMS:
            p = base / target / arm
            seal, fit = read_json(p / "sealed.json"), read_json(p / "fit.json")
            assert seal in batch["entries"]
            assert target == seal["target"] == fit["target"]
            assert arm == seal["arm"] == fit["arm"]
            assert seal["primary"] == len(fit["fine"]["accepted"])-1
            assert max(row["elapsed_s"] for row in fit["fine"]["accepted"]) <= fit["budget"] == 210.
            assert max(row["max_residual"] for row in fit["fine"]["accepted"]) <= 1e-5
            for stage in ("coarse","fine"):
                a = fit[stage]["accepted"]
                assert all(next_["fit_rel"]<prev["fit_rel"] and next_["objective"]<prev["objective"]
                           for prev,next_ in zip(a,a[1:]))
                assert max(rr["elapsed_s"] for rr in a) <= (45 if stage=="coarse" else 210)
                assert max(rr["max_residual"] for rr in a) <= 1e-5
            final = read_npz(p / "fit.npz")
            for h in {seal["primary"], seal["common"]}:
                trial = read_npz(p / f"step{h:02d}.npz")
                assert trial["x"].shape == (24,)*3 and 0 <= trial["x"].min() <= trial["x"].max() <= 7
                assert np.count_nonzero(trial["x"]) <= 768
                if h == seal["primary"]:
                    assert np.array_equal(trial["x"], final["x"])
                    assert np.array_equal(trial["fit"], final["waveform"])
                pred = read_npz(p / f"held{h:02d}.npz")
                assert pred["keys"].shape == (45927, 5)
                assert np.isfinite(pred["waveform"]).all()
                record, = [q for q in seal["predictions"] if q["step"] == h]
                assert max(r["max_residual"] for r in record["tones"]) <= 1e-5
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    base, out = args.work, args.out
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    batch = check_all(base)
    scores, waves, materials, costs, maps, trace = [], [], [], [], {}, []
    span, inr, split = {}, [], []
    for target in T:
        label = TARGETS[target]
        raw = raw_target(args.vault, label)
        frame = FRAMES[label]
        maps[label+"_gt"] = nominal_fraction(label, 24, 160)*(frame["epsilon"]-1)
        points = np.array(frame["slices_mm"])
        maps[label+"_mm"] = points
        maps[label+"_idx"] = np.floor((points+80)/(160/24)+1e-10).astype(int)
        for arm in ARMS:
            p = base / target / arm
            seal, f = read_json(p / "sealed.json"), read_json(p / "fit.json")
            span[target, arm] = (f["start_epoch"], f["start_epoch"] + f["fit_s"])
            info = dict(target=label, arm=arm)
            for row in f["coarse"]["accepted"]+f["fine"]["accepted"]:
                trace.append(dict(**info, **row))
            fit_keys = read_npz(p/"fit.npz")["keys"]
            assert np.array_equal(raw["keys"][raw["group"] == "fit_pp"], fit_keys)
            for mode in ("primary", "common"):
                h = int(seal[mode])
                audit = f["fine"]["accepted"][h]
                chosen = read_npz(p / f"step{h:02d}.npz")
                x = chosen["x"]
                maps[label+"_"+arm+("" if mode == "primary" else "_common")] = x
                pred = read_npz(p / f"held{h:02d}.npz")
                assert np.array_equal(expected_design(raw), pred["keys"])
                merged = {"keys": np.vstack((fit_keys, pred["keys"])),
                          "waveform": np.concatenate((chosen["fit"], pred["waveform"]))}
                channel_rows = scores_by_group(merged, raw, VIEW, GROUPS[:6])
                groups = {r["group"]: r for r in channel_rows if r["frequency_MHz"] == "pooled"}
                assert groups["out_tp"]["n"] == 6561
                assert abs(groups["fit_pp"]["relative_l2"] - audit["fit_rel"]) < 1e-10
                tag = dict(**info, selection=mode, step=h)
                peak = frame["epsilon"]-1
                gt = maps[label+"_gt"]
                air,core = gt <= 1e-12*peak,gt >= (1-1e-12)*peak
                delta2 = (x-gt)**2
                denom = float(np.sum(gt**2))
                details = {}
                for region,mask in (("air",air),("core",core),("boundary",~(air|core))):
                    details[region+"_n"] = int(mask.sum())
                    details[region+"_error2_over_gt2"] = float(delta2[mask].sum())/denom
                split.append(dict(**tag,**details,nominal_peak_chi=peak,peak_chi=x.max(),
                                  air_max=x[air].max(),air_above_threshold=int((x[air]>=.5).sum()),
                                  above_nominal_peak=int((x>peak).sum())))
                geom = geometry_scores(x, label, 160)
                mat, = [r for r in geom if r["variant"] == "figure" and r["threshold_chi"] == .5
                        and r["axis"] == "volume"]
                waves.extend({**tag, **r} for r in channel_rows)
                materials.extend({**tag, **r} for r in geom)
                held, = [z for z in seal["predictions"] if z["step"] == h]
                scores.append(dict(**tag, observation_id="fresnel3d_"+label+"_"+VIEW,
                                   **{key: g["relative_l2"] for key, g in groups.items()},
                                   out_tp_rms=groups["out_tp"]["complex_rms"],
                                   out_tp_count=groups["out_tp"]["n"],
                                   **{key: mat[key] for key in ("contrast_rel_l2", "iou",
                                       "inside_epsilon_rmse", "outside_epsilon_rms_over_air",
                                       "nominal_measure", "predicted_measure")},
                                   max_chi=float(x.max()), active_n=int(np.count_nonzero(x)),
                                   fit_audit_residual=audit["max_residual"],
                                   readout_residual=max(r["max_residual"] for r in held["tones"]),
                                   accepted_s=audit["elapsed_s"], fit_s=f["fit_s"],
                                   stop=f["fine"]["stop"], readout_s=held["seconds"]))
            fine = f["fine"]
            counts = {k: sum(z[k] for z in fine["ledger"].values())
                      for k in ("lu","rx","tx","corrections","fp64_audit","green_blocks")}
            trials = [q for step in fine["trace"] for q in step["trials"]]
            for step in fine["trace"]:
                for q in step["trials"]:
                    if q.get("kind")=="INR":
                        inr.append(dict(**info,step=step["step"],attempt=q["attempt"],accepted=q["accepted"],
                                        **q["inr"], **{k:q.get(k) for k in ["gain","working_prior_norm",
                                        "applied_prior_norm","filter_steps","filter_rel","fit_rel","ntones"]}))
            last = fine["accepted"][-1]
            costs.append(dict(**info, device=f["device"],budget_s=f["budget"],stop=fine["stop"],
                              start_epoch=f["start_epoch"],steps=seal["primary"],common=seal["common"],
                              fine_updates=sum(r["kind"] in ["physical","INR","fallback"] for r in fine["accepted"]),
                              coarse_steps=len(f["coarse"]["accepted"])-1,coarse_stop=f["coarse"]["stop"],
                              coarse_s=f["coarse"]["elapsed_s"],attempts_incl_seed=len(trials),
                              rejected=sum(not q["accepted"] for q in trials),
                              audit_tones=sum(q.get("ntones",0) for q in trials),
                              last_accepted_s=last["elapsed_s"], fit_s=f["fit_s"],
                              overrun_s=f["overrun_s"], cpu_s=f["cpu_s"],
                              pretrain_s=0,**fine["timing"],**fine["calls"],**counts,
                              accepted_inr=sum(r["kind"]=="INR" for r in fine["accepted"]),
                              accepted_fallback=sum(r["kind"]=="fallback" for r in fine["accepted"]),
                              max_tangent_residual=max((z.get("tangent_residual",0.)
                                                       for z in fine["trace"]), default=0.),
                              load_start=f["start_resources"]["load_1_5_15"][0],
                              load_end=fine["resources"]["load_1_5_15"][0],
                              process_peak_mib=fine["resources"]["process_peak_MiB"],
                              held_s=seal["predictions"][0]["seconds"],
                              held_cpu_s=seal["predictions"][0]["cpu_s"],
                              primary_total_s=f["fit_s"]+seal["predictions"][0]["seconds"],
                              extra_common_s=sum(r["seconds"] for r in seal["predictions"][1:])))
    write_csv(out/"inr.csv",inr)
    write_csv(out/"regions.csv",split)
    for target in T:
        a, b = (span[target, arm] for arm in ARMS)
        for r in costs:
            if r["target"] == TARGETS[target]:
                r["pair_overlap_s"] = max(0., min(a[1], b[1]) - max(a[0], b[0]))
    write_csv(out/"summary.csv", scores)
    write_csv(out/"waves.csv", waves)
    write_csv(out/"material.csv", materials)
    write_csv(out/"costs.csv", costs)
    write_csv(out/"accepted.csv", trace)
    np.savez_compressed(out/"maps.npz", **maps)
    print(json.dumps(dict(offline_s=perf_counter()-start,
                          batch_wall_s=batch["end_epoch"]-batch["start_epoch"]), indent=2))


if __name__ == "__main__":
    main()
