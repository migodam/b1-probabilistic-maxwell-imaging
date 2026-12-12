"""Optional post-scoring comparison with the exposed C and B trajectories from P5-v2."""
from audit import HERE,STORE,TARGETS,read,packet,verify,np
from pathlib import Path
import argparse,csv


def run(now,earlier,path):
    records,_=verify(now)
    assert (earlier/"all_sealed.json").is_file()
    rows=[]
    for target in TARGETS:
        for arm in ("C","B"):
            r=records[target,arm][0]
            loc=Path(target)/arm
            old=read(earlier/loc/"fit.json")
            new=r["fine"]["accepted"]
            first=old["fine"]["accepted"]
            assert r["calibration_id"]==old["calibration_id"]
            for k,(x,y) in enumerate(zip(new,first)):
                assert x["step"]==y["step"]==k
                q=loc/f"step{k:02d}.npz"
                a,b=packet(now/q),packet(earlier/q)
                rows.append(dict(target=target,arm=arm,step=k,strict_kind=x["kind"],prior_kind=y["kind"],
                    strict_s=x["elapsed_s"],prior_s=y["elapsed_s"],strict_last=len(new)-1,
                    prior_last=len(first)-1,exact_material=np.array_equal(a["x"],b["x"]),
                    exact_fit=np.array_equal(a["fit"],b["fit"]),max_difference_material=np.max(abs(a["x"]-b["x"])),
                    max_difference_fit=np.max(abs(a["fit"]-b["fit"]))))
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Paired states:",len(rows),"exact materials and PP predictions:",sum(t["exact_material"] and t["exact_fit"] for t in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=STORE)
    p.add_argument("--earlier",type=Path,default=STORE.parent/"fresnel")
    p.add_argument("--table",type=Path,default=HERE/"prior_replay.csv")
    a=p.parse_args()
    run(a.work,a.earlier,a.table)
