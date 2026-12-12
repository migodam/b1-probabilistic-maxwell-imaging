"""Zero the trainable readout, retaining the face slope, gate, projection and derivative."""
from pathlib import Path
from time import process_time,perf_counter,sleep
from tempfile import TemporaryDirectory
import argparse,csv,json
from train_cell import HERE,J,data,nn,np,metrics,imperfect,writecsv


def manual(x,eps,gate):
    ids=np.flatnonzero((x>0)&(x<nn.LIMIT))
    r=x[ids,None]
    patch=x[nn.STENCIL[ids]]
    s=np.sqrt(eps**2+(patch**2).sum(axis=1,keepdims=True)/8)
    u=r*(1-r/nn.LIMIT)
    g=u*u/(u*u+(gate*s)**2)
    # The fixed face difference is invariant under the six permutations.
    linear=patch[:,nn.ORIENT[:,0,:]]@nn.BASE
    v=r+g*(linear-linear.mean(axis=1,keepdims=True))
    output=np.empty(13824)
    output[nn.CHILD]=x[:,None]
    output[nn.CHILD[ids]]=nn.project(v,r.ravel())[0]
    assert np.max(abs(output[nn.CHILD].mean(axis=1)-x))<1e-12
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=J/"cell")
    p.add_argument("--report",type=Path,default=HERE)
    p.add_argument("--duty",type=float,default=.25)
    a=p.parse_args()
    t,c=perf_counter(),process_time()
    with np.load(a.work/"model.npz") as f:
        eps,gate=float(f["eps"]),float(f["gate"])
        raw={k:f[k] for k in f.files}
    with (a.report/"validation.csv").open() as stream:
        evidence={(int(r["index"]),r["mode"]):r for r in csv.DictReader(stream)}
    direct=nn.load(a.work/"model.npz",linear=True)
    with TemporaryDirectory(dir=a.work) as tmp:
        # Evaluate the full six-permutation network with literal zero final-layer weights.
        raw["e"]=np.zeros_like(raw["e"])
        np.savez(Path(tmp)/"zero.npz",**raw)
        explicit=nn.load(Path(tmp)/"zero.npz")
    rows=[]
    err=[]
    for i,name,truth,y in data("val"):
        for mode in ("exact","perturbed","strong"):
            x=truth if mode=="exact" else imperfect(truth,i,mode=="strong")
            output=manual(x,eps,gate)
            start=perf_counter()
            op=direct(x)
            seconds=perf_counter()-start
            full=explicit(x)
            g=op.jac-full.jac
            err.append([max(abs(op.material.ravel()-output)),np.max(abs(op.material-full.material)),
                        max(abs(g.data),default=0.),op.mean_err,seconds])
            l2,iou=metrics(output,y)
            old=evidence[i,mode]
            rows.append(dict(index=i,family=name,mode=mode,zero_l2=l2,
                             network_l2=float(old["network_l2"]),zero_iou=iou,network_iou=float(old["network_iou"])))
            delay=(process_time()-c)/a.duty-(perf_counter()-t)
            if delay>.01:sleep(delay)
    writecsv(a.report/"ablation.csv",rows)
    for mode in ("exact","perturbed","strong"):
        sub=[r for r in rows if r["mode"]==mode]
        print(mode,{k:float(np.mean([r[k] for r in sub])) for k in
              ("zero_l2","network_l2","zero_iou","network_iou")},
              "wins",sum(r["zero_l2"]>r["network_l2"] for r in sub),
              sum(r["zero_iou"]<r["network_iou"] for r in sub))
    checks=np.asarray(err)
    gen=np.random.default_rng(4777)
    u=gen.uniform(.1,5.,1728)
    d=gen.normal(size=len(u))
    dense=direct(u)
    fd=(direct(u+1e-6*d).material-direct(u-1e-6*d).material).ravel()/(2.e-6)
    receipt=dict(n=len(err),max_manual=checks[:,0].max(),max_e0_material=checks[:,1].max(),
                 max_e0_jac=checks[:,2].max(),mean_err=checks[:,3].max(),avg_s=checks[:,4].mean(),
                 dense_fd=np.linalg.norm(fd-dense.jac@d)/np.linalg.norm(fd),
                 elapsed_s=perf_counter()-t,cpu_s=process_time()-c)
    print(receipt,flush=True)
    (a.report/"ablation_check.json").write_text(json.dumps(receipt,indent=2)+"\n")
    assert checks[:,:4].max()<1.e-10 and receipt["dense_fd"]<1.e-6


if __name__=="__main__":main()
