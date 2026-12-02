"""Independent 96² physical train and holdout replay of sealed Gate-1 endpoints."""
import csv
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits

from astra_check_gate1 import ARMS, GATE, HERE, ROOT, reselect


PART2 = ROOT/".artifacts/va_cie_tap_20261201/part2_large_scale_engine"
TAP = ROOT/".artifacts/part2_tap_ready_20261202"
sys.path.insert(0,str(PART2/"inherited/track_a"))
import large_data as archive_geom


def build_view(case, band, split, geom_cache):
    name = f"f{band}_"
    with np.load(PART2/"dataset_multiband/offline"/(case+".npz")) as old:
        rx,tx,hold = (old[name+k] for k in ("rx_index","tx_index","heldout_index"))
        truth_field = np.column_stack((old[name+"noisy"],old[name+"heldout_master_noisy"]))
        truth_material = old["material_96"].ravel()
    if set(tx)&set(hold):
        raise ValueError("Part 2 has overlapping transmitter roles")
    rx_train = np.isin(rx, split["train_rx"])
    rx_hold = np.isin(rx, split["hold_rx"])
    if not (rx_train ^ rx_hold).all():
        raise ValueError("Training and held receiver IDs do not form a partition")
    src_fit = np.arange(len(tx)+len(hold))<len(tx)
    masks = {"train":rx_train[:,None]&src_fit[None,:],"source_only":rx_train[:,None]&~src_fit[None,:],
             "receiver_only":rx_hold[:,None]&src_fit[None,:],"double":rx_hold[:,None]&~src_fit[None,:]}
    with np.load(TAP/"inputs/paired/online"/(case+".npz")) as public:
        np.testing.assert_array_equal(public[name+"rx_index"],rx[rx_train])
        np.testing.assert_array_equal(public[name+"tx_index"],tx)
        np.testing.assert_array_equal(public[name+"Y"],truth_field[np.ix_(rx_train,src_fit)])
        if not np.all(public[name+"mask"]):
            masks["train"][np.ix_(rx_train,src_fit)] = public[name+"mask"]
    key = band,tuple(rx),tuple(tx),tuple(hold)
    if key not in geom_cache:
        coords = archive_geom.coords(96)
        inc = archive_geom.source_matrix(coords,band,archive_geom.angles(np.r_[tx,hold]))
        read = archive_geom.receiver_matrix(coords,96,band,archive_geom.angles(rx))
        kernel = archive_geom.make_kernel(96,band)
        geom_cache[key] = inc,read,kernel,fft2(kernel)
    return *geom_cache[key],masks,truth_field,truth_material


def apply_active(projected,active,spectrum):
    n=len(active)
    if projected.shape[0]!=n:
        raise ValueError("Support size differs from the current matrix")
    block = np.zeros((projected.shape[1],96**2),dtype=complex)
    block[:,active]=projected.T
    product = fft2(block.reshape((-1,96,96)),s=spectrum.shape,workers=1)*spectrum[None]
    crop = ifft2(product,workers=1)[:,:96,:96].reshape((-1,96**2))
    return crop[:,active].T.copy()


def dense_fields(kernel,q,active,rhs):
    n=len(q)
    y,x = np.unravel_index(active,(96,96))
    system = np.empty((n,n),dtype=complex,order="F")
    for start in range(0,n,64):
        block = slice(start,min(start+64,n))
        dy = (y[block,None]-y[None,:])%kernel.shape[0]
        dx = (x[block,None]-x[None,:])%kernel.shape[1]
        system[block] = -kernel[dy,dx]*q[None,:]
    system[np.diag_indices(n)]+=1
    return lu_solve(lu_factor(system,overwrite_a=True,check_finite=False),rhs,check_finite=False)


def bicg_fields(q,active,rhs,spectrum):
    """Independent per-source BiCGSTAB recurrences with batched FFT actions."""
    def system(v):
        return v-apply_active(q[:,None]*v,active,spectrum)
    e = rhs.copy()
    r = rhs-system(e)
    shadow = r.copy()
    basis = r.copy()
    v = np.zeros_like(r)
    rho_old = np.ones(r.shape[1],complex)
    alpha,omega = rho_old.copy(),rho_old.copy()
    rhs_norm = np.linalg.norm(rhs,axis=0)
    iterations=0
    for i in range(180):
        ids = np.flatnonzero(np.linalg.norm(r,axis=0) > 4e-11*rhs_norm)
        if not len(ids):
            break
        value = r[:,ids]
        conjugate = shadow[:,ids].conj()
        rho = np.sum(conjugate*value,axis=0)
        if i:
            beta=rho/rho_old[ids]*alpha[ids]/omega[ids]
            basis[:,ids]=value+beta*(basis[:,ids]-omega[ids]*v[:,ids])
        update = basis[:,ids]
        action = system(update)
        v[:,ids]=action
        step = rho/np.sum(conjugate*action,axis=0)
        s = value-step*action
        t = system(s)
        den = np.sum(abs(t)**2,axis=0)
        scale = np.divide(np.sum(t.conj()*s,axis=0),den,out=np.zeros_like(step),where=den>0)
        e[:,ids]+=update*step+s*scale
        r[:,ids]=s-t*scale
        rho_old[ids]=rho
        alpha[ids]=step
        omega[ids]=scale
        iterations=i+1
        if not np.isfinite(e).all():
            break
    return e,iterations


def band_check(material,view):
    inc,read,kernel,spectrum,masks,observed,_=view
    active=np.flatnonzero(material)
    q=material[active]
    start,cputime=perf_counter(),process_time()
    if len(active):
        rhs=inc[active]
        max_iter=0
        if len(active)<=3000:
            e=dense_fields(kernel,q,active,rhs)
            solver="direct_electric_field"
        else:
            e=np.empty_like(rhs)
            solver="batched_bicgstab_electric_field"
            for j in range(0,rhs.shape[1],5):
                cols=slice(j,min(j+5,rhs.shape[1]))
                block,iterations=bicg_fields(q,active,rhs[:,cols],spectrum)
                e[:,cols]=block
                max_iter=max(max_iter,iterations)
        current=q[:,None]*e
        def defect(j):
            residuals=[]
            for i in range(0,rhs.shape[1],5):
                cols=slice(i,min(i+5,rhs.shape[1]))
                diff=j[:,cols]-q[:,None]*(rhs[:,cols]+apply_active(j[:,cols],active,spectrum))
                residuals.extend(np.linalg.norm(diff,axis=0)/np.linalg.norm(q[:,None]*rhs[:,cols],axis=0))
            return float(np.max(residuals))
        backward=defect(current)
        if not np.isfinite(backward) or backward>1e-8:
            e=dense_fields(kernel,q,active,rhs)
            current=q[:,None]*e
            solver+="_plus_exact_LU"
            backward=defect(current)
        assert backward<=1e-8
        prediction=read[:,active]@current
    else:
        prediction=np.zeros_like(observed)
        backward,max_iter,solver=0.,0,"vacuum_exact"
    sums={}
    for fold,mask in masks.items():
        y=observed[mask]
        sums[fold]={"sse":float(np.linalg.norm(prediction[mask]-y)**2),
                    "signal_sq":float(np.linalg.norm(y)**2),"n":int(mask.sum())}
    return dict(sums=sums,nonzero=len(active),original_state_backward=backward,
                solver=solver,bicg_max_iterations=max_iter,wall=perf_counter()-start,cpu=process_time()-cputime)


def save(data):
    target=HERE/"astra_check_part2.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(target)


def compare_scores():
    target=HERE/"astra_check_part2.json"
    data=json.loads(target.read_text())
    with (GATE/"part2/scoring/metrics.csv").open() as handle:
        official={(r["case"],r["arm"],r["band"]):r for r in csv.DictReader(handle)
                  if r["endpoint"]=="selected"}
    keys=("train","source_only","receiver_only","double")
    max_abs={k:0. for k in (*keys,"material_l2","equal_band_train_fit")}
    count=0
    worst_state=0.
    assessments={}
    for case,arms in data["replays"].items():
        if set(arms)!=set(ARMS):
            raise ValueError("All five forward replays are required for a score comparison")
        for arm,run in arms.items():
            row=official[case,arm,"pooled"]
            assert row["audit_check"]=="verified"
            for key in keys:
                max_abs[key]=max(max_abs[key],abs(run["pooled"][key]-float(row[key])))
            m=data["paid"][case][arm]["material_l2"]
            max_abs["material_l2"]=max(max_abs["material_l2"],abs(m-float(row["relative_l2"])))
            max_abs["equal_band_train_fit"]=max(max_abs["equal_band_train_fit"],run["abs_fit_difference"])
            worst_state=max(worst_state,*(b["original_state_backward"] for b in run["bands"].values()))
            count+=1
        best_l2=min(data["paid"][case][a]["material_l2"] for a in ARMS[:3])
        best_double=min(arms[a]["pooled"]["double"] for a in ARMS[:3])
        pf_l2=data["paid"][case]["phase_flow"]["material_l2"]
        pf_double=arms["phase_flow"]["pooled"]["double"]
        assessments[case]={"best_classical_l2":best_l2,"phase_flow_l2":pf_l2,
            "best_classical_double":best_double,"phase_flow_double":pf_double,
            "joint_10pct_pass":bool(pf_l2<=.9*best_l2 and pf_double<=.9*best_double)}
    assert count==20 and max(max_abs.values())<2e-7
    data["final_score_check"]={"certified_endpoints":count,"max_abs_discrepancies":max_abs,
        "original_state_backward_max":worst_state,"cases":assessments}
    save(data)
    print(data["final_score_check"],flush=True)


def main():
    case_root=GATE/"part2/runs"
    splits=json.loads((TAP/"inputs/paired/SPLITS.json").read_text())
    cases=sorted(p.name for p in case_root.iterdir() if p.is_dir())
    queue=[(x,a) for a in ("phase_flow","dbim_tv","hard_cie") for x in (cases[0],cases[-1])]
    queue += [(x,a) for x in cases for a in ARMS if (x,a) not in queue]
    geometry, views, materials = {},{},{}
    output={"purpose":"independent original 96-square VIE train and three-fold replay",
            "arithmetic":"complex128, original real-contrast disk-pulse kernel, 1 CPU thread","paid":{},"replays":{}}
    for x in cases:
        views[x]={f:build_view(x,f,splits[x][str(f)],geometry) for f in (2,6)}
        output["paid"][x]={}
        truth=views[x][2][-1]
        for a in ARMS:
            m,fit,count=reselect(case_root/x,a)
            materials[x,a]=m
            output["paid"][x][a]=dict(fit=fit,n_audits_eligible=count,material_l2=float(
                np.linalg.norm(m-truth)/np.linalg.norm(truth)))
    save(output)
    start,cpu=perf_counter(),process_time()
    for x,arm in queue:
        m=materials[x,arm]
        bands={str(f):band_check(m,v) for f,v in views[x].items()}
        pooled={}
        for key in ("train","source_only","receiver_only","double"):
            numer=sum(b["sums"][key]["sse"] for b in bands.values())
            denom=sum(b["sums"][key]["signal_sq"] for b in bands.values())
            pooled[key]=float(np.sqrt(numer/denom))
        fit=float(np.mean([b["sums"]["train"]["sse"]/b["sums"]["train"]["signal_sq"] for b in bands.values()]))
        discrepancy=abs(fit-output["paid"][x][arm]["fit"])
        assert discrepancy<2e-7
        output["replays"].setdefault(x,{})[arm]=dict(bands=bands,pooled=pooled,
            independent_train_fit=fit,abs_fit_difference=discrepancy)
        output["cost_seconds"]={"wall":perf_counter()-start,"cpu":process_time()-cpu}
        save(output)
        print(x,arm,pooled["double"],discrepancy,[b["solver"] for b in bands.values()],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:]!=["--compare"]:
            main()
        compare_scores()
