"""Principal angles to the same-reference exact response and the Oracle response."""
from collections import Counter
from time import perf_counter

import numpy as np
from scipy import linalg

from routeb_data import load_diagnostic
from routeb_diagnostics import CFG, write_json, actual_anchors, source_packets
from routeb_operators import (
    HERE, CompatibleResponse, Disk, ExactResponse, HelmholtzResponse, build_basis, fourier, receivers, remove,
)


def diff(left, right):
    s = linalg.svdvals(remove(left, right), check_finite=False)
    return dict(max_sin_theta=float(min(1., s[0])),
                rms_sin_theta=float(np.linalg.norm(s)/np.sqrt(len(s))),
                leading_half_rms=float(np.linalg.norm(s[:(len(s)+1)//2])/np.sqrt((len(s)+1)//2)))


def run(cid):
    data = load_diagnostic(cid)
    case = data.case
    begin = perf_counter()
    counts = Counter()
    disk = Disk(case, counts)
    groups, j0 = receivers(case, CFG["receiver_rank"], counts)
    bank = fourier(case.side, 144)
    m0 = data.material_reference.reshape(-1)
    true = ExactResponse(disk, m0)
    anchors = actual_anchors(data,disk,j0,bank,groups)
    paid = {"early":data.early_material}
    if data.warm is not None:
        paid["warm"] = data.warm_material
        paid["warm2"] = data.warm_2lambda.material
    results = []
    for ref, material in paid.items():
        refx = ExactResponse(disk, material)
        apx = HelmholtzResponse(case,material,counts)
        for seed_kind in ("low","annulus","residual","residual_full"):
            anchor = ref if ref != "early" else ("early" if seed_kind.startswith("residual") else "cold")
            seeds, = source_packets(seed_kind,bank,24,disk,groups,(material,anchors[anchor]),case)
            for group, seed in zip(groups,seeds):
                comp = CompatibleResponse(apx.apply,group,material,CFG["operator_beta"],counts)
                all_bases={}
                for method, engine in (("oracle_same_seed",true.apply),("exact",refx.apply),("pde9",apx.apply),
                                       ("TQ",comp),("fourier",None)):
                    all_bases[method] = build_basis(group,bank,48,24,counts,response=engine,seed=seed).dark
                exact = all_bases.pop("exact")
                oracle = all_bases.pop("oracle_same_seed")
                results.append(dict(reference=ref, seed=seed_kind, comparison="paid_exact_vs_oracle_exact",
                                    sources=group.columns.tolist(), **diff(oracle, exact)))
                for name, basis in all_bases.items():
                    for target, baseline in (("exact",exact),("oracle_exact",oracle)):
                        results.append(dict(reference=ref, seed=seed_kind, comparison=name+"_vs_"+target,
                                            sources=group.columns.tolist(), **diff(baseline,basis)))
    write_json(HERE/"development/angles"/(cid+".json"),
               dict(case=cid, rows=results, paid_wall_s=perf_counter()-begin, counts=dict(counts)))


if __name__=="__main__":
    for id in CFG["layer2_cases"]:
        run(id)
        print("PAID ANGLES",id,flush=True)
