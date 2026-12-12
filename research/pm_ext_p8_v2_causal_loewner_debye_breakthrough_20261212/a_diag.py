"""Development diagnostics using only P8-v1's already exposed 12 load models."""
from a_model import np, vf, P8, mode_metrics
import json
base=P8.parents[1]/".artifacts"/P8.name/"a"
for file in sorted((base/"extended").glob("*.npz")):
    rec=json.loads(file.with_suffix(".json").read_text())
    scores=rec["rows"]
    winner=min(scores, key=lambda x:x["sse"]+x["k"]*np.log(x["N"]))["order"]
    with np.load(base/"scores"/file.name) as z:
        target=z["offline_target_q"]
        den=np.linalg.norm(target-z["offline_background_q"],axis=(1,2))
    with np.load(file) as z:
        print(file.stem,end=" ")
        for order in sorted({winner,int(z["selected"])}):
            poles=z[f"poles_{order}"]
            c=z[f"coeff_{order}"]
            u=vf.matrices(vf.basis(1j*z["frequency_hz"]/1e9,poles)@c, int(z["n"]))
            err=100*np.linalg.norm(u-target,axis=(1,2))/den
            info=mode_metrics(poles,c,int(z["n"]),np.median(np.linalg.norm(u,axis=(1,2))))
            print(f'r{order} e{max(err):.3f}',[(round(x["q"],1),round(x["hnorm"],6),round(x["slope"],4)) for x in info],end=" ")
        print()
