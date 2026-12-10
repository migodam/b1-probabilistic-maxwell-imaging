"""Independent read-only validation of saved operator and acquisition arrays."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
import json
import os
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1] / ".artifacts" / HERE.name
EV = HERE / "evidence"
OPERATORS = ("naive_per_code_vgf", "woodbury_block_vgf", "port_maxwell_oc_reuse", "woodbury_fused_port_control")
METHODS = {"historical_ab": "historical_ab", "tracked_ab": "continued_ab", "local_gls": "third_arm_local_gls"}


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def norm(x):
    return np.sqrt((abs(x)**2).sum(axis=(-2, -1)))


def operator_arrays(directory):
    rows = []
    old_pairs = []
    for filename in sorted(directory.glob("timing_outputs_*.npz")):
        with np.load(filename, allow_pickle=False) as archive:
            k, p, m = len(archive["codes"]), len(archive["active"]), archive["contrast"].size
            assert p == 4 and np.all(archive["contrast"] > 0)
            for quantity in ("wave", "jac"):
                shape = (k, p, p) if quantity == "wave" else (k, p, p, m)
                arrays = [archive[f"{method}_{quantity}"] for method in OPERATORS]
                assert all(x.shape == shape and np.all(np.isfinite(x)) for x in arrays)
                old_file = directory / filename.name.replace("timing_outputs_", "timing_uncompiled_")
                if old_file.is_file():
                    with np.load(old_file, allow_pickle=False) as old:
                        a = old[quantity].reshape(k, -1)
                    b = arrays[0].reshape(k, -1)
                    err = np.sqrt((abs(a-b)**2).sum(axis=1) /
                                  np.minimum((abs(a)**2).sum(axis=1), (abs(b)**2).sum(axis=1)))
                    assert all(err < 1e-13)
                    old_pairs.extend((quantity, value) for value in err)
                for (i,x), (j,y) in combinations(enumerate(arrays), 2):
                    for idx in range(k):
                        a, b = x[idx].ravel(), y[idx].ravel()
                        rel = np.sqrt(np.vdot(a-b, a-b).real / min(np.vdot(a,a).real, np.vdot(b,b).real))
                        assert rel < 1e-13, (filename, quantity, i, j, idx, rel)
                        rows.append((filename.stem,quantity,j,rel,idx,i))
    assert len(rows) == 2940 and len({r[0] for r in rows}) == 9
    for name in sorted({r[0] for r in rows}):
        print(name, *(max(r[3] for r in rows if r[0] == name and r[1] == quantity) for quantity in ("wave","jac")))
    if old_pairs:
        assert len(old_pairs) == 490
        print("Uncompiled", len(old_pairs), *(max(v for q,v in old_pairs if q == qty) for qty in ("wave","jac")))
    for subset in (2,3):
        for quantity in ("wave","jac"):
            group = [r for r in rows if r[1] == quantity and r[2] <= subset]
            print("A", len(group), max(group, key=lambda r:r[3]))


def acquisition_arrays():
    scores = {}
    group_rows = records(EV/"r3_equal_total_time.csv")
    object_rows = records(EV/"r3_equal_total_time_dut.csv")
    assert len(group_rows) == 336 and len(object_rows) == 1008
    for filename in sorted((ART/"r3_equal_total_time"/"cases").glob("*.json")):
        receipt = json.loads(filename.read_text())
        contract = receipt["contract"]
        p = contract["ports"]
        triple = not contract["arm"].startswith("ab")
        with np.load(filename.with_suffix(".npz"), allow_pickle=False) as archive:
            truth, bg = archive["offline_truth"], archive["offline_background"]
            raw = archive["legal_raw_wave"]
            clean = archive["target_clean_wave_offline"]
            noise = archive["receiver_noise_direction"]
            assert raw.shape == clean.shape == noise.shape == (7 + int(triple), 141, p, p)
            for states, interval in ((slice(0,5), "anchor_ms"), (slice(5,None), "series_ms")):
                rms = 1e-4 / np.sqrt(float(Fraction(contract[interval])))
                assert np.array_equal(raw[states], clean[states] + rms*noise[states])
            roots = archive["candidate_roots"]
            counts = np.isfinite(roots).all(axis=(-2,-1)).sum(axis=1)
            assert np.array_equal(counts, archive["passive_candidate_count"])
            ideal = np.nanargmin(norm(roots - truth[:,None]), axis=1)
            scores_c = archive["witness_whitened_score_per_candidate"]
            reject = ((scores_c <= chi2.ppf(.99, p*(p+1))).sum(axis=1) == 0) if triple else np.zeros(len(truth),bool)
            denom = norm(truth-bg)
            for method in receipt["methods"]:
                label = method["method"]
                key = METHODS.get(label, "third_arm_band_gls" if triple else "continued_ab_gls")
                solved = archive[key]
                error = 100*norm(solved-truth)/denom
                selected = np.nanargmin(norm(roots - solved[:,None]),axis=1)
                results = dict(worst_delta_q_pct=error.max(), wrong_branch_bins=(selected!=ideal).sum(),
                               witness_rejected_all_bins=reject.sum(), witness_rejected_all_multi_bins=(reject & (counts>1)).sum(),
                               ab_candidate_competitive_bins=(counts>1).sum())
                for field,val in results.items():
                    assert np.isclose(val, method[field],rtol=3e-14,atol=1e-14), (filename,label,field,val,method[field])
                scores[filename.stem,label] = results
    assert len(scores) == 600
    keys = ("scope","switch_ms","triple_budget_multiplier","ports","arm","method")
    for group in group_rows:
        matched = [r for r in object_rows if all(group[k]==r[k] for k in keys)]
        assert len(matched) == 3 and len({r["dut"] for r in matched}) == 3
        metrics = [scores[r["case_id"],r["method"]] for r in matched]
        for field in metrics[0]:
            agg = max if field == "worst_delta_q_pct" else sum
            assert np.isclose(agg(r[field] for r in metrics),float(group[field])), (group,field)
        extra = 5 * (group["scope"] == "full_5plus_series")
        N = 141 * int(group["ports"])
        switch = int(group["switch_ms"])
        dwell = int(group["triple_budget_multiplier"])
        prescribed = (3+extra)*(switch+N*dwell)
        n = int(group["arm"] != "ab")+2
        reconstructed = (n+extra)*(switch+N*float(group["series_dwell_ms"]))
        assert abs(reconstructed - prescribed)<1e-8 and prescribed == float(group["charged_total_ms"])
        anc = float(group["series_dwell_ms"]) if extra else dwell
        assert abs(anc - float(group["anchor_dwell_ms"]))<1e-12
    print("B checked",len(scores),"stored case/method pairs,",len(group_rows),"aggregate rows,",len(object_rows),"object rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("A","A-stage","B"))
    selected = parser.parse_args().mode
    if selected == "B":
        acquisition_arrays()
    else:
        operator_arrays(ART/"timing"/("staging" if selected == "A-stage" else ""))
