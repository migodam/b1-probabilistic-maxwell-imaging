"""Independent implementation tests and paired material diagnostics on 25 development objects."""
from itertools import permutations,product
from time import perf_counter,process_time,sleep
import argparse,json,sys
from pathlib import Path
from train_cell import nn,data,imperfect,metrics,writecsv,HERE,J,np
sys.path.insert(0,str(HERE.parent))
from lift import conservative
from scipy.sparse import csr_matrix,eye


def error(v,ref):
    return float(np.linalg.norm(v-ref)/max(np.linalg.norm(ref),1e-30))


def peak(mat):
    return float(np.max(abs(mat.data))) if mat.nnz else 0.


def pooled(rows):
    out=[]
    for mode in ("exact","perturbed","strong"):
        for family in ["all","polytope","shell","eccentric","columns","graded"]:
            q=[r for r in rows if r["mode"]==mode and (family=="all" or r["family"]==family)]
            counts={}
            for measure in ("l2","iou"):
                for name in ("repeat","slope","network"):
                    key=f"{name}_{measure}"
                    counts[key]=float(np.mean([r[key] for r in q]))
                sign=1 if measure=="l2" else -1
                difference=sign*np.asarray([r[f"slope_{measure}"]-r[f"network_{measure}"] for r in q])
                counts[measure+"_improved"]=int(np.sum(difference>0))
                counts[measure+"_worse"]=int(np.sum(difference<0))
                counts[measure+"_gain_min"]=float(difference.min())
            out.append(dict(mode=mode,family=family,count=len(q),**counts))
    return out


def run(args):
    t0,c0=perf_counter(),process_time()
    def pace():
        delay=(process_time()-c0)/args.duty-(perf_counter()-t0)
        if delay>.01:sleep(delay)
    op=nn.load(args.work/"model.npz")
    identity=eye(1728,format="csr")
    down=csr_matrix((np.full(13824,.125),(np.repeat(np.arange(1728),8),
                           nn.CHILD.ravel())),shape=(1728,13824))
    validate=list(data("val"))
    cases=[]
    for i,family,truth,y in validate:
        for mode in ("exact","perturbed","strong"):
            x=truth if mode=="exact" else imperfect(truth,i,mode=="strong")
            row=dict(index=i,family=family,mode=mode,coarse_l2=error(x,truth),
                     active=int(np.count_nonzero(x)))
            for name in ("repeat","slope","network"):
                t=perf_counter()
                if name=="repeat":
                    z=np.empty_like(y)
                    z[nn.CHILD]=x[:,None]
                else:
                    lift=op(x) if name=="network" else conservative(x,.219)
                    z=lift.material.ravel()
                elapsed=perf_counter()-t
                l2,iou=metrics(z,y)
                row[name+"_l2"]=l2
                row[name+"_iou"]=iou
                row[name+"_s"]=elapsed
            assert lift.jac.shape==(13824,1728) and isinstance(lift.jac,csr_matrix)
            residual=peak(down@lift.jac-identity)
            assert residual<1e-10 and lift.mean_err<1e-12 and 0<=z.min()<=z.max()<=5.5
            row.update(jac_mean_max=residual,mean_max=lift.mean_err,nnz=lift.jac.nnz,
                       peak=float(z.max()),derivative_max=peak(lift.jac))
            cases.append(row)
            pace()
    writecsv(args.report/"validation.csv",cases)
    summary=pooled(cases)
    writecsv(args.report/"families.csv",summary)
    for v in summary:
        if v["family"]=="all":print(v,flush=True)
    g=np.random.default_rng(226122)
    x=g.uniform(.20,5.27,1728)
    v=g.standard_normal(1728)
    dense=[]
    for _ in range(6):
        t=perf_counter()
        ref=op(x)
        dense.append(perf_counter()-t)
        pace()
    w=g.standard_normal((16,13824))+1j*g.standard_normal((16,13824))
    q=ref.jac@v
    wv=ref.pullback(w)@v
    h=1.e-6
    fd=(op(x+h*v).material-op(x-h*v).material).ravel()/(2*h)
    audit=dict(dense_mean_s=float(np.mean(dense)),dense_max_s=max(dense),dense_nnz=ref.jac.nnz,
               exact_mean_s=np.mean([r["network_s"] for r in cases if r["mode"]=="exact"]),
               validation_p95_s=np.percentile([r["network_s"] for r in cases],95),
               validation_max_s=max(r["network_s"] for r in cases),
               mean_max=max(r["mean_max"] for r in cases),jac_mean_max=max(r["jac_mean_max"] for r in cases),
               differential=error(fd,q),complex_pullback=error(wv,w@q),
               dense_jac_mean=peak(down@ref.jac-identity))
    assert audit["differential"]<1.e-6 and audit["complex_pullback"]<1.e-12
    # A one-sided differential at both outer box faces with arbitrary neighbors.
    corner=g.choice([0.,5.5],size=1728).astype(float)
    q0=op(corner)
    toward=np.where(corner==0,1.,-1.)*g.uniform(.2,1.,1728)
    away=q0.jac@toward
    for idx,h in enumerate((1.e-5,1.e-6,1.e-7)):
        observed=((op(corner+h*toward).material-q0.material)/h).ravel()
        audit[f"box_forward_h1e{5+idx}"]=error(observed,away)
        pace()
    audit["endpoint_tile_error"]=float(np.max(np.abs(away[nn.CHILD]-toward[:,None])))
    # Guard against all eight children being numerically within the saturation tolerance.
    near=np.where(corner==0,np.nextafter(0.,1.),np.nextafter(5.5,0.))
    close=op(near)
    audit["near_limit_jac_mean"]=peak(down@close.jac-identity)
    assert audit["endpoint_tile_error"]==0. and audit["near_limit_jac_mean"]<1e-10
    # Include air, active cells and asymmetric edge stencils in all signed permutations.
    x=validate[2][2].copy()
    x[x>0]=g.uniform(.1,5.4,size=(x>0).sum())
    edge=nn.COARSE[0,:,:].ravel()
    x[edge]=g.uniform(.1,5.4,size=len(edge))
    orig=op(x)
    symmetry=[]
    for axes in permutations(range(3)):
        for sign in product([-1,1],repeat=3):
            def perm(n):
                return np.arange(n**3).reshape((n,)*3).transpose(axes)[tuple(slice(None,None,d) for d in sign)].ravel()
            a,b=perm(12),perm(24)
            moved=op(x[a])
            err0=float(np.max(np.abs(moved.material.ravel()-orig.material.ravel()[b])))
            err1=peak(moved.jac-orig.jac[b][:,a])
            symmetry.append(dict(axes='-'.join(str(i) for i in axes),flips=''.join('+' if i>0 else '-' for i in sign),
                                 max_material=err0,max_jac=err1))
            pace()
    writecsv(args.report/"symmetry.csv",symmetry)
    audit.update(max_symmetry=max(r["max_material"] for r in symmetry),
                 max_jac_symmetry=max(r["max_jac"] for r in symmetry),group_size=len(symmetry))
    assert audit["max_symmetry"]<1.e-10 and audit["max_jac_symmetry"]<1.e-10
    audit.update(elapsed_s=perf_counter()-t0,cpu_s=process_time()-c0,duty=args.duty)
    (args.report/"checks.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=J/"cell")
    p.add_argument("--report",type=Path,default=HERE)
    p.add_argument("--duty",type=float,default=.20)
    run(p.parse_args())
