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
        arms={a:[q for q in choose(data) if q["arm"]==a] for a in "CBD"}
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
                    for a in "CD":
                        eq(q[prefix+a+"_minus_B_pp"],100*(scores[a]-scores["B"]))
                    assert (q[prefix+"B_beats_both"]=="True")==(
                        scores["B"]<min(scores["C"],scores["D"]))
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
        assert (eligible and end["B_beats_both"]=="True")==(end["passes_CD"]=="True")
        eq(end["T4_minus_B_pp"],100*(float(end["historical_T4"])-float(end["B_own_tp"])))
        assert (end["passes_CDT4"]=="True")==(
            end["passes_CD"]=="True" and float(end["T4_minus_B_pp"])>0)
        own=min(len(arm) for arm in arms.values())
        both=min(int(q[a+"_step"]) for q in prim if q["target"]==tag[0] for a in "CBD")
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
            eq(q["B_beats_both_s"],sum(float(u["duration_s"]) for u in intervals
                                         if u[pre+"B_beats_both"]=="True"))
            eq(198,float(q["available_s"])+float(q["unavailable_s"]))
        for q in choose(changes):
            expected=own if q["choice"]=="within" else both
            assert int(q["joint_step"])==expected
            if q["matched_gain_pp"]:
                eq(q["main_gain_pp"],float(q["matched_gain_pp"])+float(q["reference_change_pp"])-
                   float(q["B_change_pp"]))
    assert all(q["passes_CD"]=="True" for q in prim)==stats["strict_CD_both_replicated"]
    assert all(q["passes_CDT4"]=="True" for q in prim)==stats["strict_CDT4_both_replicated"]
    assert all(q["B_beats_both"]=="True" for q in fixed)==stats["fixed_time_diagnostic_all_pass"]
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
        assert q["arm"] in ("B","D")
        for suffix in ("candidate_peak","prior_peak"):
            x=float(q["chi_"+suffix])
            assert 0.<=x<=7
            eq(x/(1+x/3.),q["p_"+suffix])
        eq(float(q["chi_prior_peak"])-float(q["chi_candidate_peak"]),q["peak_change"])
    assert sum(int(q["files"]) for q in read("batch"))==stats["all_files"]
    assert sum(int(q["eligible"]) for q in read("batch"))==stats["original_primary_eligible"]
    print("Verified two objects, two instances,",len(data),"non-air states,",
          len(fixed),"time slices,",len(spans),"constant intervals.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=HERE)
    verify(p.parse_args().tables)
