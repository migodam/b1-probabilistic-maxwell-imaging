"""Independently reselect paid materials and reproduce selected blind fields.

Runs on the small archived Gate-1 specimens. The explicitly named diagnostic
subset uses an electric-field LU on exact nonzero support; no iteration, tuning
or Part 2 production solve is performed. Run after Gate-1 scores are sealed.
"""
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
GATE = HERE / "gate1"
ROOT = next(p for p in (Path.cwd(), *HERE.parents) if (p / "Gaussian").is_dir())
FROZEN = ROOT / ".artifacts/operator_fixedpoint_isp_20261202/gate1/data"
ARMS = ("dbim_tv", "hard_cie", "soft_cie", "phase_flow", "rytov_unwrapped")
CASES = {
    "austria_eps7_400MHz__full_fold": ("400MHz",),
    "austria_eps7_400MHz__half_fold": ("400MHz",),
    "strong_weak__full": ("single",),
    "strong_weak_null__full": ("single",),
    "closed_shell__full": ("single",),
    "closed_shell_null__full": ("single",),
    "fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01": ("2","4"),
    "fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01": ("2","4"),
}


def original_fields(online, offline, material):
    active = np.flatnonzero(material)
    if len(active)==0:
        return np.zeros_like(offline["Y"]), np.zeros_like(online["Y"]), 0.
    y,x = np.unravel_index(active, online["shape"])
    green = online["kernel0"][(y[:,None]-y[None,:])%online["kernel0"].shape[0],
                                (x[:,None]-x[None,:])%online["kernel0"].shape[1]]
    q = material[active]*(1+1j*float(online["loss"]))
    # Electric field is the unknown, in contrast to the parent current solve.
    system = np.eye(len(active))-green*q[None,:]
    b = np.column_stack((offline["B"][active],online["B"][active]))
    e = lu_solve(lu_factor(system),b)
    j = q[:,None]*e
    err = np.linalg.norm(j-q[:,None]*(b+green@j)) / max(np.linalg.norm(q[:,None]*b),1e-30)
    n = offline["B"].shape[1]
    return offline["S"][:,active]@j[:,:n], online["S"][:,active]@j[:,n:], float(err)


def load_inputs(ident,bands):
    arrays = []
    for band in bands:
        data = []
        for role in ("online","offline"):
            path = FROZEN / role / f"{ident}--{band}.npz"
            with np.load(path) as opened:
                data.append(dict(opened))
        arrays.append(data)
    return arrays


def reselect(directory, arm):
    file = directory / (arm+".json")
    receipt = json.loads(file.read_text())
    with np.load(directory / (arm+".npz")) as arrays:
        masks = np.isfinite(arrays["paid_fit"]) & (arrays["paid_wall"] <= receipt["budget_s"])
        indices = np.flatnonzero(masks)
        assert len(indices) > 0
        best = indices[np.argmin(arrays["paid_fit"][indices])]
        chosen = arrays["selected_m"]
        np.testing.assert_array_equal(chosen, arrays["paid_m"][best])
        assert abs(arrays["paid_fit"][best]-receipt["selected_fit"]) < 1e-12
        return chosen, float(arrays["paid_fit"][best]), int(len(indices))


def compare(case, band_list, materials):
    inputs = load_inputs(case, band_list)
    # All phase-flow specimens in the predetermined subset; paired classics
    # on the positive/negative weak-target specimens and Austria full ring.
    arms = ("phase_flow",) if ("fresnel" in case or "half_fold" in case) else ARMS
    reports = {}
    folds = ("source_only","receiver_only","double")
    for arm in arms:
        material, paid_fit, _ = materials[case,arm]
        squared = {key:np.zeros(2) for key in folds}
        train_errors, backward = [], []
        for online,offline in inputs:
            pred, train_pred, state_error = original_fields(online,offline,material)
            tot_truth = offline["Y"]
            for fold in folds:
                flag = offline[fold]
                y = tot_truth[flag]
                squared[fold] += [np.linalg.norm(pred[flag]-y)**2,np.linalg.norm(y)**2]
            keep = online["mask"]
            y = online["Y"][keep]
            train_errors.append(np.linalg.norm(train_pred[keep]-y)**2/np.linalg.norm(y)**2)
            backward.append(state_error)
        physics = {key:float(np.sqrt(num/den)) for key,(num,den) in squared.items()}
        physic_fit = float(np.mean(train_errors))
        assert abs(physic_fit-paid_fit) < 2e-7*max(1,abs(paid_fit))
        assert max(backward)<1e-8
        proof = dict(fields=physics,mean_band_train_sse=physic_fit,paid_fit=paid_fit,
                     state_backward_max=max(backward),nonzero=int(np.count_nonzero(material)))
        reference = inputs[0][1]
        if "material" in reference:
            truth = reference["material"].ravel()
            proof["material_relative_l2"] = float(np.linalg.norm(material-truth)/np.linalg.norm(truth))
            if "feature_fraction" in reference:
                weight = reference["feature_fraction"].ravel()
                proof["feature_mean"] = float(np.average(material,weights=weight))
                proof["feature_truth_mean"] = float(np.average(truth,weights=weight))
        reports[arm]=proof
    return reports


def part2_checks():
    directory = GATE/"part2"
    with (directory/"scoring/metrics.csv").open() as f:
        selected = {(r["case"],r["arm"],r["band"]):r for r in csv.DictReader(f)
                    if r["endpoint"]=="selected"}
    inputs = ROOT/".artifacts/va_cie_tap_20261201/part2_large_scale_engine/dataset_multiband/offline"
    results = {}
    for ident in sorted({k[0] for k in selected}):
        with np.load(inputs/(ident+".npz")) as f:
            truth = f["material_96"].ravel()
        records = {}
        for arm in ARMS:
            material,fit,count = reselect(directory/"runs"/ident,arm)
            l2 = float(np.linalg.norm(material-truth)/np.linalg.norm(truth))
            pooled = selected[ident,arm,"pooled"]
            proof = dict(paid_on_time=count,fit=fit,material_l2=l2,nonzero=int(np.count_nonzero(material)),
                         audit_status=pooled["audit_check"])
            if pooled["audit_check"]=="verified":
                assert abs(l2-float(pooled["relative_l2"]))<1e-12
                errors = {}
                for fold in ("source_only","receiver_only","double"):
                    bands = [selected[ident,arm,f] for f in ("2","6")]
                    sum_sse = sum(float(row[fold+"_sse"]) for row in bands)
                    sum_reference = sum(float(row[fold+"_signal_sq"]) for row in bands)
                    field = float(np.sqrt(sum_sse/sum_reference))
                    assert abs(field-float(pooled[fold]))<1e-12
                    errors[fold] = field
                proof["pooled_fields_recomputed_from_sealed_band_sums"] = errors
            records[arm] = proof
        complete = all(records[arm]["audit_status"]=="verified" for arm in ("phase_flow",*ARMS[:3]))
        if complete:
            classical = [records[arm] for arm in ARMS[:3]]
            phase = records["phase_flow"]
            dkey = "pooled_fields_recomputed_from_sealed_band_sums"
            l2_ratio = phase["material_l2"]/min(x["material_l2"] for x in classical)
            double_ratio = phase[dkey]["double"]/min(x[dkey]["double"] for x in classical)
            assessment = dict(l2_ratio=l2_ratio,double_ratio=double_ratio,
                              joint_pass_10pct=l2_ratio<=.9 and double_ratio<=.9)
        else:
            assessment = dict(joint_pass_10pct=None)
        results[ident] = dict(records=records,assessment=assessment)
    return results


def main():
    wall,cpu = perf_counter(),process_time()
    scores = GATE/"scoring/metrics.csv"
    with scores.open() as f:
        pooled = {(r["case"],r["arm"]):r for r in csv.DictReader(f)
                  if r["endpoint"]=="selected" and r["band"]=="pooled"}
    materials = {}
    for ident,arm in sorted(pooled):
        if not (GATE/"runs"/ident/(arm+".npz")).exists():
            continue
        materials[ident,arm]=reselect(GATE/"runs"/ident,arm)
    checks = {case:compare(case, bands, materials) for case,bands in CASES.items()}
    maxdiff = {key:0. for key in ("source_only","receiver_only","double","relative_l2")}
    for ident,records in checks.items():
        for arm,proof in records.items():
            row=pooled[ident,arm]
            assert row["audit_check"]=="verified"
            for field,value in proof["fields"].items():
                maxdiff[field]=max(maxdiff[field],abs(value-float(row[field])))
            if "material_relative_l2" in proof:
                maxdiff["relative_l2"]=max(maxdiff["relative_l2"],abs(
                    proof["material_relative_l2"]-float(row["relative_l2"])))
    assert max(maxdiff.values()) < 2e-7
    null_ratios = {}
    for ident in ("strong_weak","closed_shell"):
        neg=checks[ident+"_null__full"]["phase_flow"]
        pos=checks[ident+"__full"]["phase_flow"]
        null_ratios[ident]={"negative_to_nominal":neg["feature_mean"]/pos["feature_truth_mean"],
            "positive_to_nominal":pos["feature_mean"]/pos["feature_truth_mean"]}
    result={"already_selected_paid_arrays_rechecked":len(materials),
            "explicit_fullwave_check":checks, "null_and_detection":null_ratios,
            "max_abs_discrepancy_to_primary_scores":maxdiff,
            "cost_seconds":{"wall":perf_counter()-wall,"cpu":process_time()-cpu}}
    if (GATE/"part2/scoring/metrics.csv").is_file():
        result["part2_paid_material_and_fold_sums"] = part2_checks()
    result["cost_seconds"] = {"wall":perf_counter()-wall,"cpu":process_time()-cpu}
    (HERE/"astra_check_gate1.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(len(materials),maxdiff,null_ratios)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
