"""Legal-fit-triggered two-stage frequency continuation, with the original 27 evaluations."""

import json

import numpy as np

from te_invert import geometry_invert, save_endpoint
from te_setup import BASE, IDS, INVERSE, LEGAL

CONTINUATION=BASE/"te_continuation"


def main():
    CONTINUATION.mkdir(exist_ok=True)
    participation=[]
    for ident in IDS:
        f=INVERSE/ident
        fit=json.loads((f/"fitted_oed.json").read_text())["fit_sigma"]
        repeat=json.loads((f/"fitted_repeat.json").read_text())["fit_sigma"]
        if repeat>1.253 or fit<=2:
            continue
        g=CONTINUATION/ident
        g.mkdir(exist_ok=True)
        if not (g/"fitted_oed.json").exists():
            with np.load(LEGAL/(ident+".npz"),allow_pickle=False) as archive:
                public={name:archive[name] for name in archive if not name.startswith("repeat")}
            p=np.load(f/"initial.npz",allow_pickle=False)["parameters"]
            base,y,rec=geometry_invert(public,"base",p,True,14)
            save_endpoint(g,"base_stage",base,y,rec)
            q,waves,end=geometry_invert(public,"oed",base,True,13)
            end["base_stage_cost"]=rec["counts"]
            end["base_stage_wall_s"]=rec["wall_s"]
            end["base_stage_fit_sigma"]=rec["fit_sigma"]
            end["full_two_stage_wall_s"]=rec["wall_s"]+end["wall_s"]
            save_endpoint(g,"fitted_oed",q,waves,end)
            print(ident,"fit repeat/simultaneous/base stage/continuation",repeat,fit,rec["fit_sigma"],end["fit_sigma"],flush=True)
        participation.append(ident)
    (CONTINUATION/"CONTINUATION_SEALED.json").write_text(json.dumps({"ids":participation}))


if __name__=="__main__":
    main()
