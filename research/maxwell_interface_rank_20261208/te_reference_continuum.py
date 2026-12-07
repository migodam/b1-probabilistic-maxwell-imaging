"""Finer clean truth replay for the first sealed near-90%-bias passing TE case."""

import json

import numpy as np
from scipy.stats import ncx2

from te_generate import epsilon
from te_invert import e_shape
from te_ordered_reference import ordered_reference
from te_score import PORTS,Q95
from te_setup import IDS, RESULT, SEALED, group_from_packet


def main():
    for name in IDS:
        evidence_path=RESULT/(name+".json")
        if not evidence_path.exists():
            raise RuntimeError("Earlier specimens must be independently scored before selecting this diagnostic")
        evidence=json.loads(evidence_path.read_text())
        rows=[r for r in evidence["rows"] if r["arm"]=="fitted_oed"]
        if all(r["native_gate_1p253"] and r["external_gate_1p253"] for r in rows) and any(
                abs(r["clean_sigma"]-.327)<.05 for r in rows):
            break
    else:
        return
    with np.load(SEALED/(name+".npz"),allow_pickle=False) as catalogue:
        q={key:catalogue[key] for key in catalogue.files}
    polygons=[q[key] for key in q if key.startswith("polygon_")]
    chi=q["contrast"]
    info={"id":name,"ppw":191,"views":{}}
    with np.load(RESULT/(name+".npz"),allow_pickle=False) as frozen:
        for key in PORTS:
            higher,cost=ordered_reference(group_from_packet(q,key),
                                          lambda x,y: epsilon(polygons,chi,x,y),ppw=191)
            diff=e_shape(higher-q["clean_"+key])
            bias=e_shape(frozen["fitted_oed_native_"+key]-higher)
            info["views"][key]={"truth_151_to_191_sigma":diff,"production_clean_bias_to_191_sigma":bias,
                                "counterfactual_probability":float(ncx2.cdf(Q95,20,20*bias*bias)),
                                "reference_cost":cost}
            print(key,info["views"][key],flush=True)
    (RESULT/"finer_191_reference.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
