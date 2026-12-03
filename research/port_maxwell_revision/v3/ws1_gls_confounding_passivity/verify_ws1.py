"""Recompute scores, verify observation lineage, and generate the strong-scattering table."""
from argparse import ArgumentParser
from collections import Counter
import json

import numpy as np

from ws1_common import P04_DIR, SOLVERS, WS1_DIR, dump_json, read_npz

LABELS={
    "F2_fixed_gls":"Fixed background GLS",
    "F2_fixed_gls_covprop":"Fixed GLS + propagated uncertainty",
    "F2_gls_fisher":"GLS + Fisher-constrained update",
    "F2_immediate_joint":"Immediate joint",
    "F1_7state":"7-state plug-in",
    "Oracle":"Known instrument",
}


def read_fit_trace(row):
    base=P04_DIR if row.get("source")=="sealed_p04_table_viii" else WS1_DIR
    return base/row["arrays"]


def verify_scores(rows,fit,held,resolve_path):
    errors=np.zeros(3)
    for r in rows:
        i=r["scenario_index"]
        assert r["observation_id"]==fit["observation_ids"][i]
        assert r["holdout_observation_id"]==held["observation_ids"][i]
        with np.load(resolve_path(r),allow_pickle=False) as a:
            for key,src in (("fit_observed_raw",fit),("holdout_observed_raw",held)):
                np.testing.assert_array_equal(a[key],src["raw_obs"][i])
            assert not a["chi_initial"].any()
            chi,truth=a["chi"],a["truth"]
            rel=float(np.linalg.norm(chi-truth)/np.linalg.norm(truth))
            p,t=a["support_prediction"],a["support_truth"]
            iou=float(np.count_nonzero(p&t)/np.count_nonzero(p|t))
            delta=a["holdout_clean_raw"][-1]-a["holdout_clean_raw"][0]
            p_delta=a["holdout_predicted_raw_target"]-a["holdout_predicted_raw_background"][0]
            holdout=float(np.linalg.norm(p_delta-delta)/np.linalg.norm(delta))
            expected=[r[key] for key in ("material_l2_relative","support_iou","holdout_raw_increment_relative_clean")]
            errors=np.maximum(errors,abs(np.array([rel,iou,holdout])-expected))
        np.testing.assert_array_equal(r["material_box_real_imag"],
                                      [fit["material_box_real_upper"][i],fit["material_box_imag_upper"][i]])
    if np.max(errors)>1e-13:
        raise ValueError("Saved scores disagree with reconstructed arrays.")
    return dict(verified_rows=len(rows),
                maximum_absolute_score_delta=dict(material_l2=errors[0],iou=errors[1],holdout=errors[2]),
                budget_pairs=list(dict.fromkeys((r["iteration_limit"],r["wall_limit_seconds"]) for r in rows)),
                stops=dict(Counter(r["stop_reason"] for r in rows)))


def table_native_check(data):
    fit=read_npz(P04_DIR/"data/fit_observations.npz")
    held=read_npz(P04_DIR/"data/frequency_holdout.npz")
    rows=data["rows_120"]
    if len({(r["scenario_id"],r["solver"],r["method"]) for r in rows})!=192:
        raise ValueError("The main comparison must include 192 distinct endpoints.")
    for r in rows:
        assert r["iteration_limit"]==120 and r["wall_limit_seconds"]==90.
    base=verify_scores(rows,fit,held,read_fit_trace)
    extended=verify_scores(data["rows_180_dbim"],fit,held,read_fit_trace)
    seed_shift={}
    for name in fit["scenario_ids"]:
        matching=[r for r in rows if r["scenario_id"]==name and r["solver"]==SOLVERS[2]]
        seeds={}
        for r in matching:
            with np.load(read_fit_trace(r),allow_pickle=False) as a:
                seeds[r["method"]]=a["fit_latent_initial"]
        w=seeds["F2_immediate_joint"]
        seed_shift[str(name)]={k:float(np.linalg.norm(z-w)/np.linalg.norm(w)) for k,z in seeds.items()}
    dump_json(WS1_DIR/"table_viii_provenance.json",dict(main=base,extended_dbim=extended,
        fit_frequency_hz=float(fit["frequency_hz"]),holdout_frequency_hz=float(held["frequency_hz"]),
        main_geometry_count=5,main_conditions=8,relative_native_fft_seeds_vs_immediate=seed_shift,
        split_init_scope="same native procedure, distinct calibration-dependent seed unless otherwise specified"))
    return base,extended


def render_table(data):
    summary=data["summary_120"]
    indexed={(r["method"],r["solver"]):r for r in summary}
    lines=[r"\begin{table*}[t]",r"\centering",
           r"\caption{Strong-scattering comparison on eight simulated conditions from five geometries. Each entry reports material Rel-$L_2$, support IoU and $425$~MHz held-out raw-wave increment error (\%). All methods use the same $350$~MHz target and backend settings, with a cap of 120 iterations and 90 seconds. The split solvers derive their initial deterministic current from each observation mapping. The seven-state model uses one additional series scan. The known-instrument reference has access to the exact simulated network at both frequencies.}",
           r"\label{tab:v3-strong-gls}",r"\footnotesize",r"\begin{tabular}{@{}lcccc@{}}",r"\toprule",
           r"Calibration treatment & DBIM--GN & TSOM & FFT-TSOM & CIE-based adaptation \\",
           r"\midrule"]
    for method,name in LABELS.items():
        cells=[]
        for solver in SOLVERS:
            r=indexed[method,solver]
            cells.append("$"+f'{r["all8_mean_rel_l2"]:.3f}/{r["all8_mean_iou"]:.3f}/{100*r["all8_mean_holdout_clean"]:.1f}'+"$")
        lines.append(name+" & "+" & ".join(cells)+r" \\")
    lines.extend((r"\bottomrule",r"\end{tabular}",r"\end{table*}"))
    (WS1_DIR/"ws1_table_viii.tex").write_text("\n".join(lines)+"\n")


def extra_checks():
    choices=(("independent_phantoms_results.json",WS1_DIR/"independent_data"),
             ("table_viii_matched_results.json",P04_DIR/"data"))
    results={}
    for name,source in choices:
        product=WS1_DIR/name
        if not product.is_file():
            continue
        fit,held=(read_npz(source/f) for f in ("fit_observations.npz","frequency_holdout.npz"))
        rows=json.loads(product.read_text())["rows"]
        results[name]=verify_scores(rows,fit,held,lambda r: WS1_DIR/r["arrays"])
        grouped={}
        for r in rows:
            if r["solver"]==SOLVERS[0] or not r["method"].startswith("F2_"):
                continue
            with np.load(WS1_DIR/r["arrays"],allow_pickle=False) as a:
                key=r["scenario_id"],r["solver"]
                init=(a["fit_latent_initial"],a["chi_after_backend_initialization"])
                if key in grouped:
                    for state,before in zip(init,grouped[key]):
                        np.testing.assert_array_equal(state,before)
                grouped[key]=init
        results[name]["bitwise_equal_split_F2_starts"]=len(grouped)
    dump_json(WS1_DIR/"additional_endpoint_verification.json",results)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--additional",action="store_true")
    args=parser.parse_args()
    if args.additional:
        extra_checks()
    else:
        data=json.loads((WS1_DIR/"ws1_table_viii_results.json").read_text())
        main,extension=table_native_check(data)
        render_table(data)
        print(main,extension,flush=True)
