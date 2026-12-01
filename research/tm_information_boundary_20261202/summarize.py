"""Summarize finite-contrast witnesses and first threshold failures without pooling specimens."""
from __future__ import annotations

import argparse
import csv
import json

from baseline_methods import ARMS
from experiment_io import ARTIFACT, HERE, obs_id, unpack_id, write_csv


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def finite_witnesses(artifact):
    rows = []
    for path in sorted((artifact/"audit/witness").glob("*.json")):
        d = json.loads(path.read_text())
        s, size_key = d["case_id"].split("__")
        size = float(size_key[1:].replace("p","."))
        region_sizes = d["material"]["weighted_region_rms"]
        key = d["material"]["basis"]
        region = ("cavity" if key=="fill_cavity" else "strong" if key=="axisym_pair" else "weak")
        for aperture, a in d["aperture"].items():
            cut = {k:v for k,v in a.items() if k!="noise"}
            for rate, noise in a["noise"].items():
                pct = round(float(rate)*100)
                rows.append(dict(obs_id=obs_id(s,size,int(aperture),pct), specimen=s,size=size,
                                 aperture=int(aperture),noise_pct=pct,variant=key,region=region,
                                 region_rms_delta=region_sizes[region], max_material_delta=d["material"]["max_amplitude"],
                                 full_map_rel_delta=d["material"]["l2_relative"], **cut, **noise))
    return rows


def metric_violations(row):
    limits={"relative_l2":.35,"strong_rms":.40,"weak_rms":.20,"cavity_rms":.20,
            "background_rms":.15,"residual_over_noise_and_grid":1.01}
    return " ".join(k for k,v in limits.items() if row.get(k) and float(row[k]) > v)


def first_failures(ends):
    rows = {}
    for r in ends:
        if r["role"]=="main" and r["endpoint"]=="selected":
            specimen,size,aperture,noise=unpack_id(r["obs_id"])
            key=(specimen,aperture,noise,r["arm"])
            rows.setdefault(key,{})[size]=r
    for (s,a,n,arm), cases in sorted(rows.items()):
        sizes=sorted(cases)
        good=[x for x in sizes if cases[x]["pass_joint"]=="True"]
        bad=[x for x in sizes if cases[x]["pass_joint"]!="True"]
        yield dict(specimen=s,aperture=a,noise_pct=n,arm=arm,
                   sizes_tested=" ".join(map(str,sizes)),sizes_passed=" ".join(map(str,good)),
                   first_failure=bad[0] if bad else None,
                   first_failures_violations=metric_violations(cases[bad[0]]) if bad else "",
                   first_failure_stop=cases[bad[0]]["stop"] if bad else "",
                   recovered_after_first_break=bool(bad and good and max(good)>bad[0]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact",type=type(ARTIFACT),default=ARTIFACT)
    p.add_argument("--out",type=type(HERE),default=HERE/"results")
    args=p.parse_args()
    write_csv(args.out/"finite_witnesses.csv",finite_witnesses(args.artifact))
    endpoints=read_rows(args.out/"endpoint_scores.csv") or read_rows(args.out/"endpoint_scores_train.csv")
    write_csv(args.out/"first_failures.csv",first_failures(endpoints))
    ledger=[]
    for r in sorted((args.artifact/"logs").glob("tm*.json")):
        info=json.loads(r.read_text())
        for a,e in info.get("relative_check_field_difference",{}).items():
            if a=="independent":
                continue
            ledger.append(dict(case_id=info["case_id"], aperture=a, primary_side=info["primary"]["side"],
                               check_side=info["mesh_check"]["side"], rel_l2_gap=e, cpu_s=info["cpu_s"],
                               wall_s=info["wall_s"], linear_error=info["primary"]["linear_error"]))
    write_csv(args.out/"mesh_checks.csv",ledger)


if __name__=="__main__":
    main()
