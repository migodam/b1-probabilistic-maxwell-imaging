"""Object-first post-seal study readout. Fixed comparator/endpoint families are descriptive."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "review"
SOFT = "phaseless_soft_cie"
METHODS = ("phaseless_csi","phaseless_dbim","phaseless_hard_cie","phaseless_som","phaseless_soft_cie_amplitude")
MEASURES = ("inside_l2","source_scatter_complex","receiver_scatter_complex")


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def central(rows, key):
    return median(float(item[key]) for item in rows)


def signs(differences):
    wins = sum(d < -1e-10 for d in differences)
    losses = sum(d > 1e-10 for d in differences)
    pvalue = binomtest(wins,wins+losses,.5,alternative="greater").pvalue if wins+losses else 1
    return dict(median_difference=median(differences),wins=wins,losses=losses,ties=len(differences)-wins-losses,
                descriptive_p=float(pvalue))


def correct_holm(entries):
    order=sorted(range(len(entries)),key=lambda i: entries[i]["descriptive_p"])
    largest=0
    for k,i in enumerate(order):
        val=min(1,(len(entries)-k)*entries[i]["descriptive_p"])
        largest=max(largest,val)
        entries[i]["holm_family_p"]=largest


def syn(rows):
    values=[]
    primary=[]
    for group in ("austria","fresh16"):
        sub=[r for r in rows if r["group"]==group]
        for mode, route in sorted({(r["mode"],r["arm"]) for r in sub}):
            scores=[r for r in sub if r["mode"]==mode and r["arm"]==route]
            values.append(dict(group=group,mode=mode,arm=route,n_conditions=len(scores),
                               **{k:central(scores,k) for k in ("l2","inside_l2","background_l2","iou",
                                     "source_scatter_complex","receiver_scatter_complex","source_scatter_amplitude",
                                     "receiver_scatter_amplitude","total_cpu_s")}))
    for mode in ("total","scattered"):
        matches={(r["case"],r["arm"]):r for r in rows if r["group"]=="fresh16" and r["mode"]==mode}
        ids=sorted({c for c,_ in matches})
        assert len(ids)==16
        for other in METHODS:
            for metric in MEASURES:
                ds=[float(matches[(o,SOFT)][metric])-float(matches[(o,other)][metric]) for o in ids]
                primary.append(dict(mode=mode,control=other,measure=metric,**signs(ds)))
    correct_holm(primary)
    return values, primary


def rf(rows):
    values=[]
    for noise in (0,1,3):
        for arm in ("one_nominal","one_offdiag","two_50","two_15","three","one_oracle"):
            table=[r for r in rows if int(r["noise_percent"])==noise and r["arm"]==arm]
            objects=sorted({r["object"] for r in table})
            assert len(objects)==12
            metric_values={}
            for metric in ("inside_l2","l2","background_l2","iou","probe_total_complex","probe_scatter_complex",
                           "antenna_recovery_over_target"):
                med=median([sum(float(r[metric]) for r in table if r["object"]==o)/3 for o in objects])
                metric_values[metric]=med
            values.append(dict(noise=noise,arm=arm,independent_objects=len(objects),**metric_values))
    return values


def fresnel(rows):
    values=[]
    drives=("total","scattered")
    for contract in drives:
        for route in (SOFT,*METHODS):
            fit=[r for r in rows if r["domain"]=="amplitude_only" and r["input_arm"]==contract and
                 r["route"]==route and r["anchor_frequency"]=="True"]
            for hold in ("hold_tx","hold_rx"):
                by_schedule = {}
                for joint in (False,True):
                    v=[r for r in fit if (r["schedule"]=="2to8GHz_joint")==joint and r["split"]==hold]
                    assert len(v)==5
                    by_schedule[joint]={r["object_id"]:r for r in v}
                single,multi=by_schedule[False],by_schedule[True]
                keys=sorted(single)
                assert keys==sorted(multi)
                for metric in ("scatter_raw_complex_nrmse","scatter_raw_amplitude_nrmse","total_raw_complex_nrmse"):
                    d=[float(multi[k][metric])-float(single[k][metric]) for k in keys]
                    values.append(dict(contract=contract,arm=route,hold=hold,metric=metric,
                                       mean_single=sum(float(single[k][metric]) for k in keys)/len(keys),
                                       mean_joint=sum(float(multi[k][metric]) for k in keys)/len(keys),
                                       joint_wins=sum(x<-1e-10 for x in d),
                                       joint_losses=sum(x>1e-10 for x in d)))
    return values


def main():
    for f in ("SYNTH_PREDICTION_SEAL.json","RF_PREDICTION_SEAL.json","measured/FRESNEL_PREDICTION_SEAL.json"):
        if not (HERE/f).exists():
            raise ValueError("Formal image seal not available "+f)
    ss=read(HERE/"synthetic_results/scores.csv")
    rr=read(HERE/"rf_results/scores.csv")
    asm=json.loads((HERE/"measured/scores/INDEPENDENT_SCORE_RECEIPT.json").read_text())
    if Path(asm["seal"]).name!="FRESNEL_PREDICTION_SEAL.json":
        raise ValueError("A snapshot is still in measured/scores")
    mm=read(HERE/"measured/scores/fresnel_all_scores.csv")
    assert len(ss)==374 and len(rr)==648
    vals,primary=syn(ss)
    readout=dict(synthetic_n=len(ss),rf_n=len(rr),measured_n=asm["scored"],measured_field_rows=len(mm),
                 multiplicity="post-seal explanatory 30-way Holm family: 2 contracts × 5 fixed comparators × 3 endpoints, not preregistered",
                 synthetic=vals,signs=primary,
                 rf_object_aggregation="average over matched 8/16/24-port arrays per parent, then median over 12 SRAP parents",
                 rf=rf(rr), measured_anchor=fresnel(mm))
    (OUT/"ASTRA_IMAGE_READOUT.json").write_text(json.dumps(readout,ensure_ascii=False,indent=2)+"\n")
    print(len(vals),len(primary),asm["scored"])


if __name__=="__main__":
    main()
