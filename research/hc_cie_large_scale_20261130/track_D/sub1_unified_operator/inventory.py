"""Map each requested observation to the exact physical file and old route."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[2]/"hc_cie_tap_campaign_20261130"
sys.path.insert(0,str(STAGE))
import campaign_inputs as inp

OLD="avl_repaired"
SOURCES=inp.FRESNEL_2005_IDS+inp.FRESNEL_2001_IDS+inp.FRESNEL_2005_BALANCED_IDS
ORIGINAL96=inp.R13_IDS+inp.R14_IDS+inp.SRAP_FULL+inp.SRAP_HALF
MEASURED_OBJECT=re.compile(r"(FoamTwinDiel|FoamDielInt|FoamDielExt|twodielTM_8f|dielTM_dec8f)")
ARDIRS=dict(repair06_stage1="repair06_stage1",tap_frozen_with_archive="tap_frozen_cuda",
            tap_frozen_new_inputs="tap_frozen_cuda")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def csv_write(path, rows):
    fields = tuple(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def material(key):
    matched=MEASURED_OBJECT.search(key)
    return ("Austria" if key.startswith("austria_") else
            matched.group(1) if matched else key.split("__")[0])


def cohorts():
    from itertools import chain
    matrix={"native96":ORIGINAL96,
            "native_R13_R14":inp.R13_IDS+inp.R14_IDS,
            "native_R13":inp.R13_IDS,
            "native_R14":inp.R14_IDS,
            "native_SRAP_full":inp.SRAP_FULL,
            "native_SRAP_half":inp.SRAP_HALF,
            "matched_full_half":inp.PAIRED_APERTURE_IDS,
            "matched_full":tuple(k for k in inp.PAIRED_APERTURE_IDS if k.endswith(("_full","pw360_10x20"))),
            "matched_half":tuple(k for k in inp.PAIRED_APERTURE_IDS if k.endswith(("_half","pw180_10x20"))),
            "Austria6":inp.AUSTRIA_IDS,
            "noise_all":inp.PREPARED_NOISE_IDS,
            "noise_Austria":tuple(k for k in inp.PREPARED_NOISE_IDS if k.startswith("austria_")),
            "noise_R13":tuple(k for k in inp.PREPARED_NOISE_IDS if k.startswith("r13_")),
            "SRAP_all_layouts":inp.SRAP_FULL+inp.SRAP_HALF+inp.SRAP_EXTRA,
            "Fresnel_2001_balanced":inp.FRESNEL_2001_IDS,
            "Fresnel_2005_balanced":inp.FRESNEL_2005_BALANCED_IDS,
            "Fresnel_2005_original":inp.FRESNEL_2005_IDS,
            "Fresnel_all":SOURCES}
    for name in ("pw360","pw180","pw120","ls_arc","ls_line_opposite","ls_line_same"):
        matrix["SRAP_"+name]=tuple(k for k in matrix["SRAP_all_layouts"] if "__"+name+"_10x20" in k)
    for pct in (5,10,20,30):
        matrix[f"noise_{pct:02d}"]=tuple(k for k in inp.PREPARED_NOISE_IDS if
                k.endswith(f"__noise{pct:02d}") or k.endswith(f"__tap_noise{pct:02d}_v1"))
    assert set(chain.from_iterable(matrix.values())) == set(inp.SUPPLEMENT_IDS)
    return matrix


def old_prediction(row, canonical):
    sub=ARDIRS[Path(row["scored_file"]).stem]
    return STAGE/"results"/sub/f"{canonical}__{OLD}__cuda_graph.npz"


def load_archive():
    manifest=read(STAGE/"supplement_online/manifest.json")
    eligible={}
    with (STAGE/"all_results.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            key=row["obs_key"]
            if row["arm"] != OLD or key not in manifest["observations"]:
                continue
            if key in eligible or row["backend"]!="cuda_graph":
                raise RuntimeError(f"ambiguous old result for {key}")
            eligible[key]=row
    if set(eligible)!=set(manifest["ids"]):
        raise RuntimeError("missing old route pair")
    return manifest,eligible


def stage1_verify():
    keys = ("B","S","Y","mask","m_init","centers","source_ids","receiver_ids","_kernel0")
    for key in inp.STAGE1_IDS:
        old=inp.load_case(key,bundle=STAGE/"stage1_online")
        new=inp.load_case(key,bundle=STAGE/"supplement_online")
        for attribute in keys:
            if not np.array_equal(getattr(old,attribute),getattr(new,attribute)):
                raise RuntimeError(f"Stage1 changed public array: {key} {attribute}")
        if (old.k0,old.delta,old.lower,old.upper,old.shape)!=(new.k0,new.delta,new.lower,new.upper,new.shape):
            raise RuntimeError(f"Stage1 changed public scalar: {key}")


def main():
    manifest,archive=load_archive()
    stage1_verify()
    matrix=cohorts()
    infos=manifest["observations"]
    rows=[]
    for key in manifest["ids"]:
        meta=infos[key]
        canonical=meta.get("stored_as",key)
        prediction=old_prediction(archive[key],canonical)
        online=STAGE/"supplement_online/observations"/f"{canonical}.npz"
        if not prediction.is_file() or not online.is_file():
            raise RuntimeError(f"missing pair array: {key}")
        ref=archive[key]
        path=meta["metadata"].get("observation_path","")
        if int(ref["channels"]) != meta["channels"] or int(ref["side"]) != meta["shape"][0]:
            raise RuntimeError(f"unmatched stage contract: {key}")
        if canonical!=key:
            cr=archive[canonical]
            for k in ("rel_l2","wall_s","updates","physics_branch","phi","best_step"):
                if ref[k]!=cr[k]:
                    raise RuntimeError(f"alias data disagree: {key} {k}")
        groups=";".join(label for label,group in matrix.items() if key in group)
        old_receipt=read(prediction.with_suffix(".json"))
        case=inp.load_case(key,bundle=STAGE/"supplement_online")
        old_is_dr=ref["physics_branch"]=="repair_dr_tail"
        start=case.m_init if old_is_dr else case.historical_start
        if not np.array_equal(case.m_init,start):
            raise RuntimeError(f"initialization differs from archived route: {key}")
        rows.append(dict(observation_id=key,canonical_id=canonical,object_id=material(key),
                         stage1=key in inp.STAGE1_IDS,groups=groups,source_path=path,
                         provenance=meta["metadata"].get("provenance"),
                         channels=meta["channels"],tx=meta["tx"],rx=meta["rx"],
                         alias=key!=canonical, measured=meta["measured"],
                         upper=meta["upper"], lower=meta["lower"],
                         common_start_min=float(start.min()),common_start_max=float(start.max()),
                         old_data_regime=("lossless_DR" if ref["physics_branch"]=="repair_dr_tail"
                             else "lossless_Hard_CIE" if ref.get("visibility_retained")=="True"
                             else "capped_CIE"),
                         old_alpha_actual=old_receipt.get("alpha"),old_routing_fallback=ref.get("routing_fallback"),
                         old_updates=ref["updates"],old_qualified_audits=ref["qualified_audits"],
                         old_first_audit_qualified=old_receipt["audits"][0]["qualified"],
                         old_first_audit_phi=old_receipt["audits"][0].get("phi"),
                         old_actual_dtype=ref["actual_dtype"],old_wall_s=ref["wall_s"],
                         old_core_wall_s=ref["core_wall_s"],old_CPU_s=ref["CPU_s"],
                         old_actually_parked_workers=old_receipt.get("dispatcher_workers",1),
                         old_scores="all_results.csv:"+ref["scored_file"],
                         old_prediction=str(prediction.relative_to(STAGE))))
    csv_write(HERE/"OBSERVATION_LEDGER.csv",rows)
    write(HERE/"OBSERVATION_SUMMARY.json",dict(
        ids=len(rows),canonical=len({r["canonical_id"] for r in rows}),stage1_exact=84,
        listed_groups={k:dict(observations=len(v),objects=len({material(x) for x in v}))
                       for k,v in matrix.items()},
        old_branches=Counter(r["old_data_regime"] for r in rows if not r["alias"]),
        old_branches_stage1=Counter(r["old_data_regime"] for r in rows if r["stage1"])))
    print("332 IDs, archives replayed by exact physical ID; 84 Stage1 public arrays agree")


if __name__=="__main__":
    main()
