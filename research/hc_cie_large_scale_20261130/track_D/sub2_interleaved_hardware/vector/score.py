"""Offline evaluation using all sealed fits and common unseen Tx and Rx physical ports."""
import csv
import json

from d2_vector import (
    CONFIG, ROOT, SRAP, SURFACES, cases, family_operators, np, npy, perf_counter,
    process_time, receipt, relative, save_npz, solve, stamp, t, torch, write_json
)
from evaluate import measures

FAMILIES=("eccentric_shell","split_frame","separated_bodies","crossed_bars_layer")


def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_seal():
    path=ROOT/"online"/"cohort_seal.json"
    original=json.loads(path.read_text())
    expected={f"{name}.npz" for *_,name in cases()}
    assert original["count"]==len(expected)
    assert expected=={item["file"] for item in original["cases"]}
    for index,surface,layout,name in cases():
        with np.load(ROOT/"online"/f"{name}.npz") as pred:
            assert pred["chi"].shape==(CONFIG["coarse_n"]**3,)
            assert np.isfinite(pred["chi"]).all()
            assert np.min(pred["chi"])>=0 and np.max(pred["chi"])<=4
            assert int(pred["material_id"])==index
            assert str(pred["surface"])==surface and str(pred["layout"])==layout
        assert (ROOT/"online"/f"{name}.json").exists()
    return original


def paired(rows):
    lookup={(r["object"],r["surface"],r["layout"]):r for r in rows}
    groups={g:[g] for g in SURFACES}
    groups["object_mean_of_surfaces"]=SURFACES
    rng=np.random.default_rng(20261130)
    metrics=("l2","inside_l2","background_l2","half_iou","heldout_rel","training_data_rel")
    summary,details={},[]
    for group,surfaces in groups.items():
        sub=summary[group]={}
        for metric in metrics:
            pair=[]
            for index in CONFIG["objects"]:
                c,h=(float(np.mean([lookup[index,surface,layout][metric] for surface in surfaces]))
                     for layout in ("contiguous","helical"))
                difference=(h-c) if metric=="half_iou" else (c-h)
                pair.append((c,h,difference))
                details.append(dict(object=index,group=group,metric=metric,contiguous=c,
                                    helical=h,benefit=difference))
            (c,h,diff)=np.asarray(pair).T
            draws=diff[rng.integers(0,len(diff),size=(10000,len(diff)))]
            sub[metric]=dict(
                n=len(diff),wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                contiguous_median=float(np.median(c)),helical_median=float(np.median(h)),
                median_benefit=float(np.median(diff)),mean_benefit=float(diff.mean()),
                median_benefit_ci=np.quantile(np.median(draws,axis=1),[.025,.975]).tolist(),
                mean_benefit_ci=np.quantile(draws.mean(axis=1),[.025,.975]).tolist()
            )
    return summary,details


def score():
    sealed=read_seal()
    wall,cpu=perf_counter(),process_time()
    model,maps,held=family_operators(CONFIG["coarse_n"])
    out=ROOT/"evaluation"
    rows,ledger=[],{}
    for index,surface,layout,name in cases():
        begin=stamp(model)
        private=np.load(ROOT/"acquisition"/"private"/f"{index:02d}.npz")
        truth_file=SRAP/"sealed_truth"/f"{index:02d}.npz"
        target=np.load(truth_file)["chi"]
        fit=np.load(ROOT/"online"/f"{name}.npz")["chi"]
        noise_info=np.load(ROOT/"acquisition"/"online"/f"{name}.npz")
        y=noise_info["Y"]
        true_train=private[f"clean_{surface}_{layout}"]
        eps=private["noise"]
        s_tx,s_rx=maps[surface,layout]
        h_tx,h_rx=held
        joint=torch.cat((s_tx,h_tx),dim=1)
        j,cert=solve(model,t(fit).real,joint)
        train_prediction=npy(s_rx@j[:,:16])
        heldout_prediction=npy(h_rx@j[:,16:])
        ground_curr,ground_cert=solve(model,t(target).real,joint)
        coarse_true_train=npy(s_rx@ground_curr[:,:16])
        coarse_true_hold=npy(h_rx@ground_curr[:,16:])
        info=json.loads((ROOT/"online"/f"{name}.json").read_text())
        row=dict(
            object=index,family=FAMILIES[index//3],surface=surface,layout=layout,
            **measures(fit,target),
            training_data_rel=relative(train_prediction,y),
            training_clean_rel=relative(train_prediction,true_train),
            heldout_rel=relative(heldout_prediction,private["heldout"]),
            truth_coarse_to_fine_training_rel=relative(coarse_true_train,true_train),
            truth_coarse_to_fine_heldout_rel=relative(coarse_true_hold,private["heldout"]),
            noise_relative=relative(y,true_train),
            noise_rms_measured=float(np.sqrt(np.mean(abs(eps)**2))),
            absolute_noise_slot_replay_error=float(np.max(abs(y-true_train-eps))),
            physical_residual=cert,coarse_truth_physical_residual=ground_cert,
            replay_physical_cost=float(np.mean(abs(train_prediction-y)**2)/float(noise_info["noise_rms"])**2),
            fitted_physical_cost=info["objective"],
            accepted_steps=info["nit"],objective_calls=info["nfev"],
            inverse_wall_s=info["cost"]["wall_s"],inverse_cpu_s=info["cost"]["cpu_s"],
            stop_reason=info["message"]
        )
        rows.append(row)
        save_npz(out/f"{name}.npz",prediction_train=train_prediction, prediction_heldout=heldout_prediction,
                 true_train=true_train, true_heldout=private["heldout"],chi=fit,true_chi=target)
        ledger[name]=receipt(model,begin)
        print("D2 vector scored",name,flush=True)
    write_csv(out/"objects.csv",rows)
    summary,detail=paired(rows)
    write_csv(out/"paired_objects.csv",detail)
    write_json(out/"paired_summary.json",summary)
    write_json(out/"scoring_cost.json",dict(
        per_case=ledger,wall_s=perf_counter()-wall,cpu_s=process_time()-cpu))
    write_json(out/"offline_seal.json",dict(
        original_sealed_predictions=sealed["count"],
        scoring_count=len(rows), independent_paired_materials=len(CONFIG["objects"])))


if __name__=="__main__":
    score()
