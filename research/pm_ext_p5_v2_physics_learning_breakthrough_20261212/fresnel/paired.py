"""After sealing only, separate predicted-wave displacement and alignment with C's error."""
from pathlib import Path
from time import perf_counter
import argparse
import csv
import numpy as np

from score import (T, ARMS, HERE, TARGETS, DEFAULT_BASE, DEFAULT_VAULT, VIEW, check_all,
                   read_json, read_npz, write_csv, raw_target)
from d_fresnel_audit import align_wave


def compare(c,b,y):
    d = b-c
    err = c-y
    norm = np.linalg.norm(y)
    span = np.linalg.norm(d)
    e = np.linalg.norm(err)
    if norm <= 0:
        raise ValueError("Zero reference norm")
    cross = np.vdot(err,d).real
    difference = (np.linalg.norm(b-y)**2-e**2)/norm**2
    step2 = span**2/norm**2
    pair2 = 2*cross/norm**2
    return dict(error_C=e/norm,error_B=np.linalg.norm(b-y)/norm,change=span/norm,
                alignment_to_unexplained=(-cross/(span*e) if span*e>0 else None),
                change_squared=step2,interaction=pair2,total_delta_squared=difference,
                identity_gap=abs(difference-step2-pair2))


def influences(target, mode, keys, c, b, y):
    """Descriptive sensitivity, no refitting. Measurement directions need not be independent."""
    ref, ec, eb = np.abs(y)**2, np.abs(c-y)**2, np.abs(b-y)**2
    def gain(keep):
        return 100*(np.sqrt(ec[keep].sum())-np.sqrt(eb[keep].sum())) / np.sqrt(ref[keep].sum())
    full = gain(slice(None))
    summary, blocks = [], []
    for axis, columns in [('tx',[1,2]),('rx',[3]),('frequency',[0])]:
        labels, indices = np.unique(keys[:,columns],axis=0,return_inverse=True)
        indices = indices.ravel()
        group = []
        for i, name in enumerate(labels):
            choose = indices == i
            item = dict(target=target, selection=mode, axis=axis, block=int(name[0]),
                        tx_polar_deg=int(name[1]) if axis=='tx' else '', n=int(choose.sum()),
                        contribution=(ec[choose]-eb[choose]).sum()/ref.sum(),
                        delete_C_minus_B_pp=gain(~choose))
            group.append(item)
        assert sum(v["n"] for v in group)==len(y)==6561
        assert abs(sum(v["contribution"] for v in group)-(ec.sum()-eb.sum())/ref.sum())<1e-12
        blocks.extend(group)
        leave = [v["delete_C_minus_B_pp"] for v in group]
        summary.append(dict(target=target, selection=mode, axis=axis, blocks=len(group),
                            improved_blocks=sum(v["contribution"]>0 for v in group),
                            improved_after_delete=sum(v>0 for v in leave),
                            full_C_minus_B_pp=full, min_delete_pp=min(leave), max_delete_pp=max(leave)))
    return blocks, summary


def history(out):
    """Recheck apparently tied 2-decimal percentages against the old 24-cubed records."""
    source = HERE.parents[1] / 'port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv'
    with source.open() as stream:
        old = {r["target"]: r for r in csv.DictReader(stream)
               if r["view"]==VIEW and r["arm"]=="dbim_continuation" and float(r["z_mm"])==0}
    with (out/"summary.csv").open() as stream:
        current = {(r["target"], r["arm"]):r for r in csv.DictReader(stream) if r["selection"]=="primary"}
    checks = []
    for label, cut in [("TwoCubes",.5455),("CubeSpheres",.5415)]:
        c,b = [float(current[label,k]["out_tp"]) for k in ("C","B")]
        h = float(old[label]["out_tp_rel_l2"])
        checks.append(dict(target=label, historical_24=h, historical_reported=cut,
                           C=c, B=b, C_minus_B_pp=100*(c-b),
                           historical_minus_B_pp=100*(h-b), reported_minus_B_pp=100*(cut-b),
                           beats_C_and_reported=b<min(c,cut), beats_C_and_record=b<min(c,h)))
    write_csv(out/"historical.csv",checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    start = perf_counter()
    check_all(args.work)
    rows = []
    accepted = []
    blocks, sensitivity = [], []
    with np.load(args.out/"maps.npz") as maps:
        for target in T:
            label = TARGETS[target]
            raw = raw_target(args.vault,label)
            p = {a:args.work/target/a for a in ARMS}
            end = {a:read_json(p[a]/"sealed.json") for a in ARMS}
            rec = {a:read_json(p[a]/"fit.json")["fine"]["accepted"] for a in ARMS}
            for k in range(min(len(rec[a]) for a in ARMS)):
                snapshots = [read_npz(p[a]/f"step{k:02d}.npz") for a in ARMS]
                x0,x1=(s["x"] for s in snapshots)
                y0,y1=(s["fit"] for s in snapshots)
                accepted.append(dict(target=label,index=k,kind_C=rec["C"][k]["kind"],
                                     kind_B=rec["B"][k]["kind"],cpu_C=rec["C"][k]["cpu_s"],
                                     cpu_B=rec["B"][k]["cpu_s"],x_difference_norm=np.linalg.norm(x1-x0),
                                     x_reference_norm=np.linalg.norm(x0),
                                     fit_prediction_difference_norm=np.linalg.norm(y1-y0),
                                     fit_prediction_reference_norm=np.linalg.norm(y0)))
            for mode in ("primary","common"):
                data = {}
                x = {}
                for a in ARMS:
                    h = end[a][mode]
                    x[a] = read_npz(p[a]/f"step{h:02d}.npz")["x"]
                    z = read_npz(p[a]/f"held{h:02d}.npz")
                    w = read_npz(p[a]/f"step{h:02d}.npz")
                    fit = read_npz(p[a]/"fit.npz")
                    data[a] = dict(keys=np.vstack((fit["keys"],z["keys"])),
                                   waveform=np.r_[w["fit"],z["waveform"]])
                rows.append(dict(target=label, selection=mode, group="nominal_material",
                                 **compare(x["C"],x["B"],maps[label+"_gt"])))
                for group in ["fit_pp","cross_only","in_pp","in_tp","out_pp","out_tp"]:
                    keep = raw["group"]==group
                    y = raw[VIEW][keep]
                    c,b = (align_wave(data[a],raw["keys"][keep]) for a in ARMS)
                    assert np.isfinite(c).all() and np.isfinite(b).all()
                    rows.append(dict(target=label, selection=mode, group=group, **compare(c,b,y)))
                    if group=="out_tp":
                        detail, summary = influences(label, mode, raw["keys"][keep], c, b, y)
                        blocks.extend(detail)
                        sensitivity.extend(summary)
    write_csv(args.out/"wave_change.csv",rows)
    write_csv(args.out/"path_change.csv",accepted)
    write_csv(args.out/"direction_blocks.csv",blocks)
    write_csv(args.out/"sensitivity.csv",sensitivity)
    history(args.out)
    print("offline paired diagnostics seconds",perf_counter()-start)


if __name__=="__main__":
    main()
