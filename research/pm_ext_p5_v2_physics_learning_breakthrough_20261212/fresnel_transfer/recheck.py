"""Recompute rankings, timing slices and decompositions using only public CSV files."""
import argparse
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def eq(x,y):
    assert abs(float(x)-float(y))<1.e-10,(x,y)


def verify(root):
    def read(name):
        with (root/(name+".csv")).open(encoding="utf-8",newline="") as f:
            return list(csv.DictReader(f))
    data=read("state_scores")
    matched=read("prefix_checks")
    prim=read("primary_compare")
    common=read("fixed_steps")
    fixed=read("fixed_time")
    changes=read("endpoint_changes")
    totals=read("duration")
    spans=read("intervals")
    stats=json.loads((root/"clock_result.json").read_text())
    assert len(fixed)==16 and len(prim)==4 and len(totals)==8
    assert len(data)==len(set((q["target"],q["instance"],q["arm"],q["step"]) for q in data))
    sources={(q["target"],q["arm"],q["step"]):q for q in matched}
    for q in data:
        assert float(q["accepted_s"]) <= 198 and float(q["original_residual"])<=1.e-5
        if q["source"]=="same_state_repeat":
            assert q["instance"]=="first" and not q["own_tp"]
            witness=sources[q["target"],q["arm"],q["step"]]
            assert witness["identical_material"]=="True"
            eq(witness["repeat_own_tp"],q["diagnostic_tp"])
        elif q["source"]=="unavailable":
            assert not q["own_tp"] and not q["diagnostic_tp"]
        else:
            eq(q["own_tp"],q["diagnostic_tp"])
        assert bool(q["primary_s"])==(q["source"]=="primary")
    for end in prim:
        tag=end["target"],end["instance"]
        def choose(rows):
            return [q for q in rows if (q["target"],q["instance"])==tag]
        arms={a:[q for q in choose(data) if q["arm"]==a] for a in "CBND"}
        def check(q,rows):
            for a,r in rows.items():
                if r:
                    assert q[a+"_step"]==r["step"] and q[a+"_source"]==r["source"]
                    eq(q[a+"_accepted_s"],r["accepted_s"])
                    for col in ("own_tp","diagnostic_tp"):
                        assert q[a+"_"+col]==r[col]
                else:
                    assert not q[a+"_step"]
            for prefix,column in (("own_","own_tp"),("","diagnostic_tp")):
                ok=all(r and r[column] for r in rows.values())
                assert ok==(q[prefix+"complete"]=="True")
                if ok:
                    scores={a:float(r[column]) for a,r in rows.items()}
                    for a in "CND":
                        eq(q[prefix+a+"_minus_B_pp"],100*(scores[a]-scores["B"]))
                    assert (q[prefix+"B_beats_all"]=="True")==(
                        scores["B"]<min(scores["C"],scores["N"],scores["D"]))
        def at(seconds):
            found={}
            for a,block in arms.items():
                seen=[q for q in block if float(q["accepted_s"])<=seconds]
                found[a]=max(seen,key=lambda q:int(q["step"])) if seen else None
            return found
        final=at(198.)
        check(end,final)
        eligible=all(float(q["primary_s"])<=210. and q["own_primary_eligible"]=="True" for q in final.values())
        assert eligible==(end["all_eligible"]=="True")
        assert (eligible and end["B_beats_all"]=="True")==(end["passes_CND"]=="True")
        eq(end["T4_minus_B_pp"],100*(float(end["historical_T4"])-float(end["B_own_tp"])))
        assert (end["passes_CNDT4"]=="True")==(
            end["passes_CND"]=="True" and float(end["T4_minus_B_pp"])>0)
        own=min(len(arm) for arm in arms.values())
        both=min(int(q[a+"_step"]) for q in prim if q["target"]==tag[0] for a in "CBND")
        assert len(choose(common))==own
        for q in choose(common):
            j=int(q["step"])
            check(q,{a:r[j-1] for a,r in arms.items()})
            assert (q["common_within"]=="True")== (j==own)
            assert (q["common_across"]=="True")== (j==both)
        assert sorted(int(q["cutoff_s"]) for q in choose(fixed))==[120,150,180,198]
        for q in choose(fixed):
            t=float(q["cutoff_s"])
            rows=at(t)
            check(q,rows)
            for a,row in rows.items():
                yes=bool(row and row["primary_s"] and float(row["primary_s"])<=t)
                assert yes==(q[a+"_primary_on_disk"]=="True")==bool(q[a+"_tp_on_disk"])
        edge=0.
        for q in choose(spans):
            eq(edge,q["start_s"])
            eq(q["duration_s"],float(q["end_s"])-edge)
            check(q,at(edge))
            edge=float(q["end_s"])
        eq(edge,198.)
        for q in choose(totals):
            pre="own_" if q["scope"]=="own_wave_only" else ""
            intervals=[u for u in choose(spans) if u[pre+"complete"]=="True"]
            eq(q["available_s"],sum(float(u["duration_s"]) for u in intervals))
            eq(q["B_beats_all_s"],sum(float(u["duration_s"]) for u in intervals
                                         if u[pre+"B_beats_all"]=="True"))
            eq(198,float(q["available_s"])+float(q["unavailable_s"]))
        for q in choose(changes):
            expected=own if q["choice"]=="within" else both
            assert int(q["joint_step"])==expected
            if q["matched_gain_pp"]:
                eq(q["main_gain_pp"],float(q["matched_gain_pp"])+float(q["reference_change_pp"])-
                   float(q["B_change_pp"]))
    assert all(q["passes_CND"]=="True" for q in prim)==stats["strict_CND_both_replicated"]
    assert all(q["passes_CNDT4"]=="True" for q in prim)==stats["strict_CNDT4_both_replicated"]
    assert all(q["B_beats_all"]=="True" for q in fixed)==stats["fixed_time_diagnostic_all_pass"]
    assert all(q["source"] in ("primary","common","post") for q in data)
    assert all(q["instance"] in ("forward","reverse") for q in data)
    for q in read("historical_B")+read("historical_B_steps"):
        if q["old_tp"]:
            eq(q["old_minus_new_pp"],100*(float(q["old_tp"])-float(q["new_tp"])))
        eq(q["peak_reduction"],float(q["old_peak"])-float(q["new_peak"]))
        now,=[r for r in data if (r["target"],r["instance"],r["arm"],r["step"])==
              (q["target"],q["instance"],"B",q["new_step"])]
        eq(now["peak"],q["new_peak"])
        eq(now["own_tp"],q["new_tp"])
    for q in read("prior_candidates"):
        assert q["arm"] in ("B","N","D")
        m,h,g,A=(float(q[x]) for x in ("mass","second","gradient2","amplitude"))
        assert 0<=float(q["chi_candidate_peak"])<=7 and 0<=float(q["chi_prior_peak"])<=A
        eq(A,min(7.,(h+.25*g)/m) if m>0 else 0.)
        eq(float(q["chi_prior_peak"])-float(q["chi_candidate_peak"]),q["peak_change"])
        eq(float(q["prior_mass"])-m,q["prior_mass_change"])
        assert abs(float(q["prior_mass_change"]))<=1.e-11*max(1.,m)
        assert int(q["prior_full"])+int(q["prior_edge"])<=int(q["candidate_support"])<=1152
    geometries=read("fraction_scores")
    lookup={(q["target"],q["instance"],q["arm"],q["step"]):q for q in geometries}
    assert len(lookup)==len(geometries)==len(data)
    for q in data:
        h=lookup[q["target"],q["instance"],q["arm"],q["step"]]
        for field in ("fit_pp","peak","own_tp","accepted_s"):
            eq(q[field],h[field])
        eq(float(h["chi_rel"])**2,sum(float(h[x]) for x in ("fraction2","over2","cross2")))
        eq(float(h["fraction_rel"])**2,h["fraction2"])
        eq((float(h["global_ratio"])-1.)**2,h["scale_loss2"])
        eq(float(h["chi_rel"])**2,float(h["scale_loss2"])+float(h["orthogonal2"]))
        eq(float(h["fraction_volume_cells"])/float(h["nominal_volume_cells"])-1,h["signed_volume_bias"])
        eq(float(h["mass"])/float(h["a0"])/float(h["nominal_volume_cells"])-1,h["mass_bias"])
        assert sum(int(h[x+"_n"]) for x in ("air","interior","interface"))==24**3
        for field in ("chi","fraction","over"):
            eq(float(h["chi_rel"])**2 if field=="chi" else h[field+"2"],
               sum(float(h[x+"_"+field+"2"]) for x in ("air","interior","interface")))
    for q in read("amplitude"):
        a,u,e=[float(q[k]) for k in ("a0","uncorrected","estimated_A")]
        eq(q["uncorrected_error"],u-a)
        eq(q["corrected_error"],e-a)
        eq(q["abs_error_reduction"],abs(u-a)-abs(e-a))
        assert abs(float(q["pre_filter_mass_error"]))<=1.e-11
        if q["accepted"]=="True":
            h=lookup[q["target"],q["instance"],q["arm"],q["accepted_step"]]
            eq(q["accepted_mass"],h["mass"])
            eq(q["accepted_peak"],h["peak"])
            eq(q["own_tp"],h["own_tp"])
            eq(q["post_filter_relative_shift"],float(h["mass"])/float(q["candidate_mass"])-1)
        else:
            assert not q["accepted_step"] and not q["accepted_mass"]
    plans=json.loads((HERE/"freeze.json").read_text())
    hist=read("historical_endpoints")
    assert len(hist)==len(set((q["archive"],q["target"],q["arm"]) for q in hist))==48
    assert {q["archive"] for q in hist}==set(plans["historical"])
    assert all(float(q["wall_s"])<=210 and q["eligible"]=="True" for q in hist)
    for q in prim:
        label=q["target"]
        best=min(float(row["tp"]) for row in hist if row["target"]==label)
        b=float(q["B_own_tp"])
        nominal=plans["nominal_gates"][label]
        eq(best,q["historical_strict_best"])
        eq(nominal,q["nominal_target"])
        eq(100*(best-b),q["best_minus_B_pp"])
        eq(100*(nominal-b),q["nominal_minus_B_pp"])
        assert (q["passes_full"]=="True")==(
            q["passes_CNDT4"]=="True" and b<best and b<nominal)
    joint=read("joint_scores")
    assert len(joint)==len(set((q["instance"],q["target"],q["mode"]) for q in joint))==12
    for q in joint:
        t,r,m=q["target"],q["instance"],q["mode"]
        src=prim if m=="primary" else [w for w in common if w["common_"+m]=="True"]
        y,=[w for w in src if w["target"]==t and w["instance"]==r]
        for a in "CBND":
            assert q[a+"_step"]==y[a+"_step"]
            h=lookup[t,r,a,y[a+"_step"]]
            for key in ("fraction_rel","chi_rel","own_tp","peak","mass_bias","signed_volume_bias"):
                eq(h[key],q[a+"_"+key])
        for a in "CND":
            eq(float(q[a+"_fraction_rel"])-float(q["B_fraction_rel"]),q[a+"_minus_B_fraction"])
            eq(y[a+"_minus_B_pp"],q[a+"_minus_B_tp_pp"])
        f=all(float(q[a+"_minus_B_fraction"])>0 for a in "CND")
        v=all(float(q[a+"_minus_B_tp_pp"])>0 for a in "CND")
        assert (q["wins_fraction"]=="True")==f and (q["wins_tp"]=="True")==v
        assert (q["wins_both"]=="True")== (v and f)
    assert stats["strict_all"]==all(q["passes_full"]=="True" for q in prim)
    for key,field in (("mechanism_fraction_all","wins_fraction"),("mechanism_waves_all","wins_tp"),
                      ("mechanism_joint_all","wins_both")):
        assert stats[key]==all(q[field]=="True" for q in joint if q["mode"]=="across")
    assert stats["common_states"]==len(matched)
    for field in ("identical_material","identical_pp","identical_tp"):
        assert stats[field]==sum(q[field]=="True" for q in matched)
    assert sum(int(q["files"]) for q in read("batch"))==stats["all_files"]
    assert sum(int(q["eligible"]) for q in read("batch"))==stats["original_primary_eligible"]
    metric=read("metric")
    progress=read("metric_steps")
    tones=read("metric_tones")
    def key(r):
        return tuple(r[k] for k in ("instance","target","direction","attempt"))
    assert len(metric)==len(set(map(key,metric)))==stats["metric_calls"]
    assert len(progress)==65*len(metric)
    assert stats["metric_accepted"]==sum(q["accepted"]=="True" for q in metric)
    assert len(metric)==sum(q["arm"]=="B" for q in read("prior_candidates"))
    for r in metric:
        v=[q for q in progress if key(q)==key(r)]
        assert [int(q["adam_steps"]) for q in v]==list(range(65))
        for q in v:eq(q["total"],float(q["image"])+float(q["pp"]))
        for field in ("image","pp","total"):
            eq(v[0][field],r["first_"+field])
            eq(v[-1][field],r["adam_"+field])
        eq(r["mass_total"],float(r["mass_pp"])+float(r["mass_image"]))
        assert float(r["total_prior_s"])>=float(r["total_s"])+float(r["fraction_s"])
        assert max(float(r[k]) for k in ("jv_error","normal_error","trace_error"))<=plans["max_product_error"]
        eq(r["basis_trace"],float(r["active"]=="True"))
        if int(r["size"])>0:
            block=[q for q in tones if key(q)==key(r)]
            assert len(block)==13
            assert sum(int(q["rows"]) for q in block)==int(r["n_keys"])
            eq(sum(float(q["trace"]) for q in block),r["trace"])
            if r["active"]=="True":eq(sum(float(q["trace_fraction"]) for q in block),1.)
        if r["accepted"]=="True":
            assert r["audit_tones"]=="13" and r["accepted_step"]
    eq(sum(float(q["total_s"]) for q in metric),stats["gram_total_s"])
    network=read("same_network")
    assert len(network)==stats["common_network_pairs"]
    assert sum(q["common_pair"]=="True" for q in network)==4
    for r in network:
        t,tag,j=r["target"],r["instance"],r["step"]
        for field in ("own_tp","fit_pp","chi_rel","fraction_rel","accepted_s","peak"):
            for a in "BN":eq(lookup[t,tag,a,j][field],r[a+"_"+field])
            if field not in ("accepted_s","peak"):
                eq(100*(float(r["N_"+field])-float(r["B_"+field])),r["N_minus_B_"+field+"_pp"])
        assert (r["common_pair"]=="True")== (int(j)==min(int(r["final_N"]),int(r["final_B"])))
    bn=read("network_waves")
    assert len(bn)==len(network)
    for q in bn:
        item,=[r for r in network if all(r[k]==q[k] for k in ("instance","target","step"))]
        eq(item["N_minus_B_own_tp_pp"],q["N_minus_B_pp"])
        eq(q["squared_gain"],float(q["own_tp_N"])**2-float(q["own_tp_B"])**2)
        eq(q["squared_gain"],-float(q["movement_squared"])-float(q["interaction"]))
        eq(q["squared_gain"],float(q["modulus_squared_gain"])+float(q["phase_squared_gain"]))
    comp=read("round6_B")
    seq=read("round6_steps")
    assert len(comp)==12
    for r in comp+seq:
        lim=min(int(q[k]) for q in comp if q["target"]==r["target"] for k in ("old_last","new_last"))
        assert int(r["across"])==lim
        assert int(r["within"])==min(int(r["old_last"]),int(r["new_last"]))
        if r["mode"] in ("within","across"):
            assert r["old_step"]==r["new_step"]==r[r["mode"]]
        elif r["mode"]=="primary":
            assert r["old_step"]==r["old_last"] and r["new_step"]==r["new_last"]
        else:
            assert r["old_step"]==r["new_step"] and int(r["new_step"])<=int(r["within"])
        current=lookup[r["target"],r["instance"],"B",r["new_step"]]
        for k in ("own_tp","fit_pp","fraction_rel","chi_rel"):
            eq(current[k],r["new_"+k])
            eq(100*(float(r["old_"+k])-float(r["new_"+k])),r["old_minus_new_"+k+"_pp"])
        assert (r["tp_improved"]=="True")== (float(r["old_own_tp"])>float(r["new_own_tp"]))
    assert stats["mechanism_round6_all"]==all(q["tp_improved"]=="True" for q in comp if q["mode"]=="across")
    print("Verified two objects, two instances,",len(data),"non-air states,",
          len(fixed),"time slices,",len(spans),"constant intervals.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=HERE)
    verify(p.parse_args().tables)
