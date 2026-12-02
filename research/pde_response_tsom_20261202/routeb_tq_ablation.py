"""Remove PDE propagation but preserve the weighted receive-constrained projection."""
from collections import Counter
from time import perf_counter

import numpy as np

from routeb_data import load_diagnostic
from routeb_diagnostics import CFG, measure, physical_packet, source_packets, write_json
from routeb_operators import HERE, Disk, ExactResponse, HelmholtzResponse, CompatibleResponse, build_basis, fourier, receivers


def probe(cid):
    started=perf_counter()
    data=load_diagnostic(cid)
    case=data.case
    counts=Counter()
    disk=Disk(case,counts)
    mtrue=data.material_reference.reshape(-1)
    m=data.early_material
    exact=ExactResponse(disk,mtrue)
    jtrue=exact.apply(mtrue[:,None]*case.B)
    groups,jd=receivers(case,CFG["receiver_rank"],counts)
    bank=fourier(case.side,80)
    anchor=physical_packet(disk,case,m,jd,bank,groups,rank=24)
    seeds,=source_packets("residual_full",bank,24,disk,groups,(m,anchor),case)
    pde=HelmholtzResponse(case,m,counts)

    def identity(x, adjoint=False):
        return x
    records=[]
    for name in ("fourier","TQ_identity","TQ_pde"):
        builds=[]
        for group,seed in zip(groups,seeds):
            apply=None if name=="fourier" else CompatibleResponse(
                identity if name=="TQ_identity" else pde.apply, group,m,CFG["operator_beta"],counts)
            builds.append(build_basis(group,bank,48,24,counts,response=apply,seed=seed))
        row,_=measure(disk,groups,builds,mtrue,jtrue,anchor,case)
        records.append(dict(arm=name,**row[1],added_rank=[b.response for b in builds]))
    return dict(case=cid,rows=records,wall_s=perf_counter()-started,counts=dict(counts))


if __name__=="__main__":
    out=HERE/"development/tq_weighted_identity"
    for name in CFG["layer2_cases"]:
        run=probe(name)
        write_json(out/(name+".json"),run)
        print("PAID TQ IDENTITY",name, flush=True)
