"""Audit the Table VIII common-start extension and calculate paired comparisons."""
from collections import Counter, defaultdict
from itertools import product
import csv
import json
from os.path import relpath

import numpy as np

from verify_ws1 import verify_scores
from ws1_common import P04_DIR, SOLVERS, STATE_IDS, WS1_DIR, dump_json, read_npz

MATCHED=("F2_fixed_gls","F2_fixed_gls_covprop","F2_gls_fisher")
IMMEDIATE="F2_immediate_joint"
FIELDS=("material_l2_relative","support_iou","holdout_raw_increment_relative_clean")
PARENT_CONDITIONS=("nl01_small_dots","nl02_ring","nl03_lbar","nl04_shell","nl05_double")
PRESELECTED=("nl04_shell","nl05_double")
FIT_STATES=(0,1,2,3,4,6)


def load_json(path):
    return json.loads(path.read_text())


def identity(row):
    return row["scenario_id"],row["solver"],row["method"]


def precision_delta(new,old):
    return dict(bitwise_equal=(new.shape==old.shape and new.dtype==old.dtype
                               and new.tobytes()==old.tobytes()),
                max_absolute_difference=float(np.max(np.abs(new-old))),
                relative_difference=float(np.linalg.norm(new-old)/max(np.linalg.norm(old),1e-30)))


def check_initialization(records,baseline,fit):
    keys=("fit_latent_initial","chi_after_backend_initialization","fit_Z_b")
    comparisons=[]
    shared=read_npz(WS1_DIR/"table_viii_matched_submissions/common_input_at_350.npz")["latent_start"]
    expected_states=[STATE_IDS[i] for i in FIT_STATES]
    for group, base in baseline.items():
        name, solver = group
        initial={}
        assert base["consumed_state_ids"]==expected_states
        with np.load(P04_DIR/base["arrays"],allow_pickle=False) as source:
            historical={key:source[key] for key in keys}
        now = [records[name,solver,method] for method in MATCHED]
        assert np.array_equal(historical["fit_latent_initial"],shared[base["scenario_index"]])
        for r in now:
            assert r["consumed_state_ids"]==expected_states
            for key in ("tv_weight","tv_epsilon","fit_frequency_hz","iteration_limit","wall_limit_seconds"):
                assert r[key]==base[key]
            with np.load(WS1_DIR/r["arrays"],allow_pickle=False) as data:
                initial[r["method"]]={key:data[key] for key in
                    (*keys,"initial_link_a","initial_link_t","initial_link_d","fit_used_raw")}
        local = initial[MATCHED[0]]
        for r in now:
            t = initial[r["method"]]
            keys_own = (*keys,"initial_link_a","initial_link_t","initial_link_d")
            for key in keys_own:
                np.testing.assert_array_equal(t[key],local[key])
            np.testing.assert_array_equal(t["fit_used_raw"],fit["raw_obs"][r["scenario_index"],list(FIT_STATES)])
            differences={key:precision_delta(t[key],historical[key]) for key in keys}
            if any(result["relative_difference"]>1e-12 for result in differences.values()):
                raise RuntimeError(f"Unmatched historical initialization: {group}, {r['method']}, {differences}")
            comparisons.append(dict(scenario_id=name,solver=solver,method=r["method"],differences=differences))
    return comparisons


def check_reused_rows(records):
    earlier=load_json(WS1_DIR/"table_viii_matched_results.json")["rows"]
    reused=[r for r in earlier if r["solver"] in SOLVERS[1:]]
    for old in reused:
        current=records[identity(old)].copy()
        assert current.pop("source")=="sealed_two_condition_comparison" and current==old
    return len(reused)


def verify_paired_noise(fit,offline):
    states=defaultdict(list)
    for i,material in enumerate(fit["material_ids"]):
        states[str(material)].append(i)
    if "raw_noise" not in offline:
        return {"distinct_parent_geometries":len(states),"paired_noise_saved_in_offline":False}
    rows={}
    for material,indices in states.items():
        noise=offline["raw_noise"][indices]
        for copy in noise[1:]:
            np.testing.assert_array_equal(copy,noise[0])
        rows[material]={"scenario_ids":[str(fit["scenario_ids"][i]) for i in indices],
                        "variant_noise_byte_equal":True}
    return rows


def mean_fields(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in FIELDS}


def summarize(collection,conditions):
    output=[]
    for solver,method in product(SOLVERS[1:],(*MATCHED,IMMEDIATE)):
        d=[collection[name,solver,method] for name in conditions]
        grouped=defaultdict(list)
        for row in d:
            grouped[row["material_id"]].append(row)
        per_geometry={material:mean_fields(group) for material,group in grouped.items()}
        output.append(dict(solver=solver,method=method,
                           eight_conditions=mean_fields(d),
                           five_primary_geometries=mean_fields([collection[name,solver,method] for name in PARENT_CONDITIONS]),
                           geometry_balanced={k:float(np.mean([s[k] for s in per_geometry.values()])) for k in FIELDS},
                           two_initial_conditions=mean_fields([collection[name,solver,method] for name in PRESELECTED]),
                           per_geometry=per_geometry,stops=dict(Counter(r["stop_reason"] for r in d)),
                           n_meeting_joint_quality_criterion=sum(r["scientific_gate_success"] for r in d)))
    return output


def pairwise(collection,conditions):
    result=[]
    for solver,method in product(SOLVERS[1:],(*MATCHED[1:],IMMEDIATE)):
        a=[collection[name,solver,MATCHED[0]] for name in conditions]
        b=[collection[name,solver,method] for name in conditions]
        per=[dict(scenario_id=name,material_id=x["material_id"],difference={k:x[k]-y[k] for k in FIELDS})
             for name,x,y in zip(conditions,a,b)]
        measures={}
        for key in FIELDS:
            values=np.array([row["difference"][key] for row in per])
            wins=values>0 if key=="support_iou" else values<0
            measures[key]=dict(fixed_wins=int(np.count_nonzero(wins)),exact_ties=int(np.count_nonzero(values==0.)),
                               median_fixed_minus_comparison=float(np.median(values)),
                               max_abs_paired_difference=float(np.max(np.abs(values))))
        result.append(dict(solver=solver,comparison=method,per_condition=per,**measures))
    return result


def main():
    expanded=load_json(WS1_DIR/"table_viii_full_matched_results.json")["rows"]
    fit,held,offline=(read_npz(P04_DIR/"data"/f) for f in (
        "fit_observations.npz","frequency_holdout.npz","offline_truth_and_circuit.npz"))
    conditions=fit["scenario_ids"].tolist()
    records={identity(r):r for r in expanded}
    assert set(records)==set(product(conditions,SOLVERS[1:],MATCHED))
    archived=load_json(WS1_DIR/"ws1_table_viii_results.json")["rows_120"]
    old=[r for r in archived if r["method"]==IMMEDIATE and r["solver"] in SOLVERS[1:]]
    baseline={(r["scenario_id"],r["solver"]):r for r in old}
    assert set(baseline)==set(product(conditions,SOLVERS[1:]))
    collection=records | {identity(r):r for r in old}
    scores=verify_scores(expanded,fit,held,lambda r: WS1_DIR/r["arrays"])
    historic_scores=verify_scores(old,fit,held,lambda r: P04_DIR/r["arrays"])
    compared=check_initialization(records,baseline,fit)
    groups=summarize(collection,conditions)
    ranks=[]
    scopes=("eight_conditions","five_primary_geometries","geometry_balanced","two_initial_conditions")
    for solver,scope,field in product(SOLVERS[1:],scopes,FIELDS):
        branches=[r for r in groups if r["solver"]==solver]
        branches.sort(key=lambda row:row[scope][field],reverse=field=="support_iou")
        ranks.append(dict(solver=solver,scope=scope,metric=field,
                          ranks=[dict(method=r["method"],value=r[scope][field]) for r in branches]))
    extras=[dict(method=m,observation_permission=p) for m,p in (
        ("F1_7state","One extra series scan and a different terminal background estimate"),
        ("Oracle","True instrument and background supplied to its own terminal-background operator"))]
    new=[r for r in expanded if r["source"]=="eight_condition_extension"]
    assert len(new)==54
    dump_json(WS1_DIR/"table_viii_full_matched_audit.json",dict(
        scores=scores,historical_immediate_joint_scores=historic_scores,init_comparisons=compared,
        reused_scores_unchanged=check_reused_rows(records),parent_noise_pairing=verify_paired_noise(fit,offline),
        new_estimates=dict(count=len(new),statuses=dict(Counter(r["status"] for r in new)),
                           stops=dict(Counter(r["stop_reason"] for r in new)),
                           median_wall_seconds=float(np.median([r["wall_seconds"] for r in new])),
                           max_wall_seconds=max(r["wall_seconds"] for r in new)),
        external_references=extras,summary=groups,pairwise_fixed_vs_other=pairwise(collection,conditions),ranks=ranks))
    cols=("scenario_id","material_id","solver","method",*FIELDS,"iteration_limit","wall_limit_seconds",
          "outer_iterations","stop_reason","wall_seconds","cpu_seconds","status","source","arrays")
    with (WS1_DIR/"table_viii_full_matched_with_immediate.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=cols,extrasaction="ignore")
        writer.writeheader()
        for name,solver,method in product(conditions,SOLVERS[1:],(*MATCHED,IMMEDIATE)):
            row=collection[name,solver,method]
            folder=P04_DIR if method==IMMEDIATE else WS1_DIR
            writer.writerow({**row,"arrays":relpath(folder/row["arrays"],WS1_DIR)})
    print(f"{len(expanded)} matched estimates and {len(old)} immediate-joint references verified.",flush=True)
    for key in ("fit_latent_initial","chi_after_backend_initialization","fit_Z_b"):
        largest=max(row["differences"][key]["relative_difference"] for row in compared)
        bitwise=sum(row["differences"][key]["bitwise_equal"] for row in compared)
        print(f"{key}: {bitwise}/{len(compared)} bitwise equal, max relative difference {largest:.2e}",flush=True)


if __name__=="__main__":
    main()
