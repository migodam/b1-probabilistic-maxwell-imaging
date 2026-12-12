"""Offline scoring only. Require complete 24³ and 48³ prediction seals first."""
from contract import (np, HERE, OUT, OLD, VIEW, TARGETS, METHODS, TONES, HI, angle_mask, PARENT)
from d_fresnel_audit import (raw_target, align_wave, wave_scores, scores_by_group,
                              volume_scores, cached_fractions, read_json, read_npz,
                              write_csv, TARGETS as LABELS, FRAMES)
import csv

EVIDENCE = HERE/"evidence"
GROUPS = ("cross_only","in_pp","in_tp","out_pp","out_tp")


def demanded_seals():
    for case in TARGETS:
        for method in METHODS:
            for protocol in ("main","angles"):
                folder = OUT/protocol/case/method
                yield folder/"fit.json"
                yield folder/"training.npz"
                for grid in ([24,48] if protocol=="main" else [24]):
                    yield folder/f"readout{grid}.json"
                    yield folder/f"prediction{grid}.npz"


def check_seals():
    missing = [str(f) for f in demanded_seals() if not f.is_file()]
    if missing:
        raise SystemExit("Not sealed: "+", ".join(missing[:4]))


def equal_source_errors(keys,y,p):
    # One normalization per (frequency, Tx azimuth, Tx polar). The fixed
    # instrument gain and conjugation cancel between numerator and denominator.
    _,groups = np.unique(keys[:,:3],axis=0,return_inverse=True)
    power = np.bincount(groups,weights=np.abs(y)**2)
    if not np.all(power>0):
        raise ValueError("Invalid zero measured-energy source")
    error = np.bincount(groups,weights=np.abs(p-y)**2)
    return len(power),float(np.sqrt(np.mean(error/power)))


def main():
    check_seals()
    EVIDENCE.mkdir(exist_ok=True)
    summary,angles,waves,history,gaps = [],[],[],[],[]
    for case in TARGETS:
        label = LABELS[case]
        raw = raw_target(OLD,label)
        ref = cached_fractions(label,24,160,"figure")
        eps = FRAMES[label]["epsilon"]
        for method in METHODS:
            tag = dict(target=label,method=method,device="CPU",observation_id=f"fresnel3d_{label}_{VIEW}")
            for protocol in ("angles","main"):
                d = OUT/protocol/case/method
                rec = read_json(d/"fit.json")
                fit = read_npz(d/"training.npz")
                coarse = read_npz(d/"prediction24.npz")
                read24 = read_json(d/"readout24.json")
                b = rec["selected"]
                assert rec["protocol"]==protocol and rec["case"]==case and rec["method"]==method
                assert 0<=b["time"]<rec["budget"] and b["rho"]<=1e-5 and read24["max_residual"]<=1e-5
                assert np.isfinite(fit["material"]).all() and np.all((fit["material"]>=0)&(fit["material"]<=7))
                assert np.all(fit["material"][1]==0)
                assert np.isfinite(coarse["waveform"]).all()
                id24 = raw["group"]=="fit_pp"
                if protocol=="angles":
                    id24 &= raw["keys"][:,0]==4000
                    angular = angle_mask(raw["keys"])
                    fitmask = id24 & (angular=="train")
                else:
                    fitmask = id24
                assert np.array_equal(raw["keys"][fitmask],fit["keys"])
                train = wave_scores(fit["waveform"],raw[VIEW][fitmask])
                assert abs(train["relative_l2"]-b["err"])<1e-6
                met = volume_scores(fit["material"][0].astype(float),ref,eps,(160/24)**3)
                interior = ref>=1-1e-12
                meta = dict(**tag,training_rows=train["n"],fit_rel_l2=train["relative_l2"],
                            fit_seconds=rec["fit_seconds"],fit_cpu_seconds=rec["fit_cpu_seconds"],
                            budget_s=rec["budget"],selected_step=b["step"],selected_s=b["time"],
                            selected_residual=b["rho"],stop=rec["stop"],
                            readout24_s=read24["seconds"],max_vie24=read24["max_residual"],
                            inside_rel_l2=met["inside_epsilon_rmse"]/(eps-1) if interior.any() else None,**met)
                if protocol=="angles":
                    assert not set(map(tuple,fit["keys"])).intersection(map(tuple,coarse["keys"]))
                    assert np.array_equal(raw["keys"][id24&(angular!="train")],coarse["keys"])
                    for group in ("source","receiver","both"):
                        selected = id24 & (angular==group)
                        part = wave_scores(align_wave(coarse,raw["keys"][selected]),raw[VIEW][selected])
                        angles.append(dict(**meta,group=group,**part))
                    continue
                fine = read_npz(d/"prediction48.npz")
                read48 = read_json(d/"readout48.json")
                assert read48["max_residual"]<=1e-5 and len(fine["keys"])==6561
                assert np.isfinite(fine["waveform"]).all()
                assert np.all(fine["keys"][:,4]==1) and set(fine["keys"][:,0])==set(HI)
                count,er = equal_source_errors(fit["keys"],raw[VIEW][fitmask],fit["waveform"])
                assert count==13*81
                meta["equal_source_rms"] = er
                delta = fine["waveform"]-align_wave(coarse,fine["keys"])
                meta.update(readout48_s=read48["seconds"],max_vie48=read48["max_residual"],
                            fine_coarse_delta_by_observed=float(np.linalg.norm(delta)/np.linalg.norm(
                                raw[VIEW][raw["group"]=="out_tp"])),
                            total_seconds=rec["fit_seconds"]+read24["seconds"]+read48["seconds"])
                for grid,packet,keys in [(24,coarse,GROUPS),(48,fine,("out_tp",))]:
                    for result in scores_by_group(packet,raw,VIEW,keys):
                        waves.append(dict(**tag,grid=grid,**result))
                        if result["frequency_MHz"]=="pooled":
                            meta[f'{result["group"]}_{grid}'] = result["relative_l2"]
                ranks = [r for block in rec["subspaces"].values() for r in block["dominant_ranks"]]
                if ranks:
                    meta.update(dominant_rank_min=min(ranks),dominant_rank_median=float(np.median(ranks)),
                                dominant_rank_max=max(ranks))
                for h in rec["history"]:
                    if h["event"]=="current":
                        trace = list(h["frequencies"].values())
                        row = {k:sum(x[k] for x in trace) for k in trace[0]}
                        assert row["after"]<=row["before"]+1e-4*max(1,row["before"])
                        row["relative_lock_defect"] = float(np.sqrt(row["lock_leakage2"]/max(row["jd2"],1e-40)))
                        if h["step"]==b["step"]:
                            upper = float(np.sqrt(row["after"]/count))
                            gaps.append(dict(**tag,selected_step=b["step"],n_sources=count,
                                             auxiliary_objective=row["after"],aux_data_rms_upper=upper,
                                             physics_data_rms=er,
                                             physics_aux_gap_lower=max(0.,er-upper)))
                            meta.update(lock_relative=row["relative_lock_defect"],
                                        aux_dominant_energy_fraction=row["jd2"]/(row["jd2"]+row["complementary2"]))
                        history.append(dict(**tag,step=h["step"],event="auxiliary",elapsed_s=h["elapsed_s"],**row))
                    else:
                        history.append(dict(**tag,**{k:v for k,v in h.items() if not isinstance(v,dict)}))
                for field in ("fp32","fp64","physical_rhs","aux_forward","aux_adjoint","fallback_rhs"):
                    meta[f"{field}_fit_count"] = sum(k[field] for k in rec["accounting"].values())
                summary.append(meta)
    with (PARENT/"evidence/d_fresnel_summary.csv").open() as stream:
        baselines = [x for x in csv.DictReader(stream) if x["target"] in {LABELS[c] for c in TARGETS}
                     and x["arm"] in ("dbim","dbim_continuation","cie","chaumet")]
    write_csv(EVIDENCE/"reference_T4.csv",baselines)
    write_csv(EVIDENCE/"main.csv",summary)
    write_csv(EVIDENCE/"auxiliary_gap.csv",gaps)
    write_csv(EVIDENCE/"angles.csv",angles)
    write_csv(EVIDENCE/"waves.csv",waves)
    write_csv(EVIDENCE/"trajectory.csv",history)
    for r in summary:
        print(r["target"],r["method"],r["contrast_rel_l2"],r["iou"],r["out_tp_24"],r["out_tp_48"])


if __name__=="__main__":
    main()
