"""Closer-start Austria epsilon-r=4 physical control on both fixed folds."""
import json
from time import perf_counter,process_time
import numpy as np
from threadpoolctl import threadpool_limits

from exact import Ports, norm2
from prepare import DATA,HERE,load
from upper_regional import check


def main():
    begin,cpu=perf_counter(),process_time()
    rows=[]
    with threadpool_limits(limits=1,user_api="blas"):
        for aperture in ("full","half"):
            tick=perf_counter()
            case=f"austria_eps4_400MHz__{aperture}_fold"
            filename=case+"--400MHz.npz"
            online,off = (load(DATA/k/filename) for k in ("online","offline"))
            q,r=check(online,off,initial_scale=.98)
            op=Ports(online)
            j,_,_,_=op.forward(q,incident=off["B"])
            y=off["S"]@j
            true=off["material"].ravel()
            jt,_,_,_=op.forward(true,incident=off["B"])
            yt=off["S"]@jt
            errors={}
            floor={}
            for key in ("source_only","receiver_only","double"):
                fixed=off[key]
                errors[key]=float(np.sqrt(norm2((y-off["Y"])[fixed])/norm2(off["Y"][fixed])))
                floor[key]=float(np.sqrt(norm2((yt-off["Y"])[fixed])/norm2(off["Y"][fixed])))
            # The native observed split has the same relative working noise scale.
            base_noise=op.delta/np.sqrt(op.scale)
            verified=r["qualified"] and all(errors[k] <= 2*(floor[k]+base_noise) for k in floor)
            r.update(qualified=bool(verified), held=errors, truth_grid_held=floor, relative_noise=base_noise,
                     starter_l2=.02,scope="known-geometry .98 near-truth original-frequency restart")
            rows.append(dict(case=case,band="400MHz",group="basin",elapsed_wall_s=perf_counter()-tick,**r))
            np.save(HERE/"upper_material"/(case+"--closer.npy"),q)
            print(case,r,flush=True)
    (HERE/"upper_austria.json").write_text(json.dumps(dict(rows=rows,wall_s=perf_counter()-begin,
                                                           cpu_s=process_time()-cpu),indent=2)+"\n")

if __name__=="__main__":
    main()
