"""Offline replay of start and jump boundaries, including nonmonotone paths."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from experiment_io import (
    APERTURES, ARTIFACT, HERE, NOISES, SPECIMENS, angular_indices, load_observation,
    material_metrics, obs_id, prefix, score_endpoint, write_csv,
)
from frequency_relay import FINAL, LADDER, context_id
from score_campaign import checks, reference


def read_stages(folder):
    resolved = {}
    for path in folder.glob("*.json"):
        if path.name.endswith(".error.json"):
            continue
        data = path.with_suffix(".npz")
        if data.is_file():
            r = json.loads(path.read_text())
            resolved[tuple(r["route"])] = (r, data)
    return resolved


def score_context(job):
    artifact, raw, context, add_holdout = job
    specimen, aperture, noise = context
    table = read_stages(raw / context_id(*context))
    out, references = [], {}
    for route, (log, data) in sorted(table.items(),key=lambda k:(k[0][-1], len(k[0]), k[0])):
        target = route[-1]
        side = log["side"]
        if target not in references:
            identifier = obs_id(specimen,target,aperture,noise)
            obs = load_observation(artifact,identifier)
            t,c,f,tx,rx,val,htx,hrx = reference(
                artifact,prefix(specimen,target),side,obs_id(specimen,target,360,1),
            )
            select = np.ix_(angular_indices(tx,obs.tx),angular_indices(rx,obs.rx))
            references[target] = obs,t,c[select],f[select],tx,rx,val,htx,hrx,[None]
        obs,t,c,f,tx,rx,val,htx,hrx,holder = references[target]
        with np.load(data) as v:
            m,y = v["selected_m"],v["selected_data"]
            start = material_metrics(v["start_m"],t)
        row = score_endpoint(m,y,t,obs,f,float(np.linalg.norm(c-f)))
        if add_holdout and target in FINAL:
            row.update(checks(obs,tx,rx,htx,hrx,val,side,m,holder))
        ladder = tuple(x for x in LADDER if x <= target)
        anchor = route[0] == LADDER[0]
        adjacent = route == tuple(x for x in ladder if x>=route[0])
        prefix_jump = len(route)>1 and route[:-1]==tuple(x for x in LADDER if x<=route[-2])
        span = 1. if len(route)==1 else target/route[-2]
        ancestors = [table[route[:i+1]][0] for i in range(len(route))]
        trial = log.get("first_trial") or {}
        out.append(dict(
            obs_id=log["obs_id"],specimen=specimen,aperture=aperture,noise_pct=noise,
            size=target,route=" ".join(f"{x:g}" for x in route),stages=len(route),
            start_size=route[0],previous_size=route[-2] if len(route)>1 else None,
            last_ratio=span,last_delta_ka=np.pi*(target-route[-2]) if len(route)>1 else None,
            max_jump=max((b/a for a,b in zip(route,route[1:])),default=1.),
            anchor=anchor,adjacent=adjacent,prefix_jump=prefix_jump,
            direct=len(route)==2,target_only=len(route)==1,
            actual_cpu_s=log["cpu_s"],actual_wall_s=log["wall_s"],
            path_cpu_s=sum(a["cpu_s"] for a in ancestors), path_serial_wall_s=sum(a["wall_s"] for a in ancestors),
            path_ports=sum(a["fitted_ports"] for a in ancestors),
            stop=log["stop"],updates=log["updates"],
            initial_fit=log["initial_rel_res"],initial_rel_l2=start["relative_l2"],
            first_trial_gain_ratio=trial.get("agreement"),first_trial_accepted=trial.get("accepted"),
            **row,
        ))
    return out


def colon_free(values):
    return " ".join(f"{x:g}" for x in values)


def reduce_results(rows, phase):
    out = []
    for identifier, cases in group_final(rows).items():
        row = cases[0]
        if phase.get(identifier, {}).get("all_baselines_failed") != "True":
            continue
        lanes = [x for x in cases if x["adjacent"] and x["stages"]>1]
        jumps = [x for x in cases if x["prefix_jump"]]
        jumps.sort(key=lambda x:x["last_ratio"])
        direct = [x for x in cases if x["direct"]]
        passing = sorted(x["start_size"] for x in lanes if x["pass_joint"])
        observed = sorted(x["start_size"] for x in lanes)
        jpass = [x["last_ratio"] for x in jumps if x["pass_joint"]]
        jfail = [x["last_ratio"] for x in jumps if not x["pass_joint"]]
        first_fail = min(jfail,default=None)
        out.append(dict(obs_id=identifier, specimen=row["specimen"], size=row["size"],
                        aperture=row["aperture"],noise_pct=row["noise_pct"],
                        direct_from_air_completed=any(x["target_only"] for x in cases),
                        anchor_chain_completed=any(x["anchor"] for x in lanes),
                        anchor_chain_pass=any(x["anchor"] and x["pass_joint"] for x in lanes),
                        start_tested=colon_free(observed), start_passed=colon_free(passing),
                        lowest_start_pass=min(passing,default=None),highest_start_pass=max(passing,default=None),
                        lower_start_fail_count=sum(passing and x<max(passing) and x not in passing for x in observed)
                        if passing else 0,
                        jumps_tested=len(jumps), jumps_passed=len(jpass),
                        jump_pass_ratios=colon_free(jpass), jump_fail_ratios=colon_free(jfail),
                        max_jump_pass=max(jpass,default=None), first_jump_fail=first_fail,
                        pass_after_failed_ratio=bool(jpass and first_fail is not None and max(jpass)>first_fail),
                        direct_edges_tested=len(direct),direct_edges_passed=sum(x["pass_joint"] for x in direct),
                        direct_origins=colon_free(sorted(x["start_size"] for x in direct)),
                        direct_origins_passed=colon_free(sorted(x["start_size"] for x in direct if x["pass_joint"])),
                        direct_max_ratio=max((x["last_ratio"] for x in direct if x["pass_joint"]),default=None),
                        best_material_rel_l2=min(x["relative_l2"] for x in cases),
                        best_new_freq_residual=min(x["rel_y_fit"] for x in cases)))
    return out


def group_final(rows):
    groups = {}
    for row in rows:
        if row["size"] in FINAL:
            groups.setdefault(row["obs_id"],[]).append(row)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact",type=type(ARTIFACT),default=ARTIFACT)
    p.add_argument("--raw",type=type(HERE),default=HERE/"relay_results")
    p.add_argument("--out",type=type(HERE),default=HERE/"results")
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--phase-map",type=type(HERE))
    p.add_argument("--holdout",action="store_true")
    o=p.parse_args()
    jobs=[(o.artifact,o.raw,(s,a,n),o.holdout) for s in SPECIMENS for a in APERTURES for n in NOISES]
    with ProcessPoolExecutor(max_workers=o.jobs) as pool:
        rows=sum(pool.map(score_context,jobs),[])
    write_csv(o.out/"relay_stages.csv",rows)
    phase_file=o.phase_map or o.out/"phase_map.csv"
    with phase_file.open() as h:
        phase={r["obs_id"]:r for r in csv.DictReader(h)}
    write_csv(o.out/"relay_boundaries.csv",reduce_results(rows,phase))
    print(f"{len(rows)} sealed frequency stages")


if __name__=="__main__":
    main()
