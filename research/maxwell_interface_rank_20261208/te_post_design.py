"""Replay whole 12D TE tangents at predictions already chosen from legal data."""

import json
from pathlib import Path

import numpy as np

from te_front import Exterior, Geometry, SIZE
from te_setup import BASE_GROUP, DESIGN_HOLD, HOLD, IDS, INVERSE, LEGAL, RESULT
from te_setup import SIGMA, group_from_packet


def real_j(j):
    v=j.reshape(-1,SIZE)/SIGMA
    return np.r_[v.real,v.imag]


def score(J,H):
    _,s,v=np.linalg.svd(J,full_matrices=False)
    rank=int(np.sum(s > 1e-10*s[0]))
    omitted=np.linalg.norm(H@v[rank:].T,2) if rank<len(s) else 0.
    if omitted > 1e-9*np.linalg.norm(H,2) or not rank:
        return dict(rank=rank,gain=None,singular=s.tolist(),null_held_response=float(omitted))
    gamma=np.linalg.svd((H@v[:rank].T)/s[:rank],compute_uv=False)[0]
    return dict(rank=rank,gain=float(gamma),singular=s.tolist(),null_held_response=float(omitted))


def main():
    if not (INVERSE/"ALL_PREDICTIONS_SEALED.json").exists():
        raise RuntimeError("Requires completed endpoint freeze")
    RESULT.mkdir(exist_ok=True)
    path=RESULT/"endpoint_design.json"
    outcome={}
    for ident in IDS:
        with np.load(INVERSE/ident/"fitted_oed.npz",allow_pickle=False) as episode:
            p=episode["parameters"]
        with np.load(LEGAL/(ident+".npz"),allow_pickle=False) as episode:
            newgroup=group_from_packet(episode,"oed")
        names=["design_angle","design_freq","independent_angle","independent_freq"]
        targets=(*DESIGN_HOLD,*HOLD.values())
        geom=Geometry(p,True)
        base=real_j(Exterior(BASE_GROUP).assemble(geom,p,True,True)[1])
        new=real_j(Exterior(newgroup).assemble(geom,p,True,True)[1])
        whole={}
        for name,group in zip(names,targets,strict=True):
            h=real_j(Exterior(group).assemble(geom,p,True,True)[1])
            whole[name]={key:score(np.vstack((base,other)),h) for key,other in
                         (("repeat",base),("oed",new))}
        outcome[ident]=whole
        path.write_text(json.dumps(outcome,indent=2,ensure_ascii=False))
        print(ident,{a:{b:round(q["gain"],3) if q["gain"] is not None else "infty"
                           for b,q in t.items()} for a,t in whole.items()},flush=True)


if __name__=="__main__":
    main()
