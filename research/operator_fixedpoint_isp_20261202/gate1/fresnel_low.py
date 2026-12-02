"""Prepare 2+4 GHz views of the same official calibrated 2005 files."""
import json
from time import perf_counter, process_time
import sys

import numpy as np
from scipy.special import hankel1,j1
from threadpoolctl import threadpool_limits

from prepare import DATA, HERE, ROOT, load
from exact import Ports, norm2
from run import run_arm

RESTORE = ROOT/".artifacts/va_cie_tap_20261201/part1_current_space/fresnel_restore"
sys.path.insert(0, str(RESTORE))
from r8_acquisition import incident_fit, load_file, operators
from track4_masks import deduplicate, edge_keys, edge_set

SPECIMENS = ("FoamTwinDielTM", "FoamDielIntTM")
FREQUENCIES = ("2", "4")


def views(name):
    raw = ROOT/"research/delegated/a2_literature/data/2005_iop_21_6_S09"/(name+".exp")
    side,width = 32,.2
    h=width/side
    axis = (np.arange(side)+.5)*h-width/2
    yy,xx = np.meshgrid(axis,axis,indexing="ij")
    centers=np.c_[xx.ravel(),yy.ravel()]
    ref_folds=None
    for band in FREQUENCIES:
        _, Y, I = load_file(raw,float(band))
        tx=np.flatnonzero(np.isfinite(Y).any(axis=0))
        rx=np.arange(len(Y))
        Y,I=Y[:,tx],I[:,tx]
        tx_deg=(360*tx/len(tx)).astype(int)
        tx_hold = tx%3==1
        rx_hold = ((rx%9==4) | np.isin(rx,tx_deg[tx_hold])) & ~np.isin(rx,tx_deg[~tx_hold])
        masks=dict(train_mask=(~rx_hold[:,None]) & (~tx_hold[None,:]),
                   source_only=(~rx_hold[:,None]) & tx_hold[None,:],
                   receiver_only=rx_hold[:,None] & (~tx_hold[None,:]),
                   double=rx_hold[:,None] & tx_hold[None,:])
        seen=set()
        keys=edge_keys(tx_deg,rx,True)
        for key in ("double","source_only","receiver_only","train_mask"):
            masks[key]=deduplicate(masks[key] & np.isfinite(Y),keys,seen)
            seen.update(edge_set(keys,masks[key]))
            if not masks[key].any():
                raise ValueError("Empty physical fold")
        masks["joint_physical"]=masks["double"].copy()
        if ref_folds is None:
            ref_folds=masks
        for label,mask in masks.items():
            np.testing.assert_array_equal(mask,ref_folds[label])
        directions=lambda a:1.67*np.c_[np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))]
        src,rec=directions(tx_deg),directions(rx)
        k=2*np.pi*float(band)*1e9/299792458.
        ports=operators(centers,src,rec,h,k,dense=False)
        B, cal, _ = incident_fit(I,src,rec,centers,k)
        ro=int(2*side)
        kernel=np.zeros((ro,ro), complex)
        off=np.arange(1-side,side)
        dx,dy=np.meshgrid(off,off,indexing='ij')
        dist=h*np.hypot(dx,dy)
        dist[side-1,side-1]=h
        ka=k*ports["radius"]
        kern=.5j*np.pi*ka*j1(ka)*hankel1(0,k*dist)
        kern[side-1,side-1]=.5j*np.pi*ka*hankel1(1,ka)-1
        kernel[np.ix_(off%ro,off%ro)]=kern
        mask=masks["train_mask"]
        cols,rows=mask.any(axis=0),mask.any(axis=1)
        sel=np.ix_(rows,cols)
        train=np.where(mask[sel],Y[sel],0)
        online=dict(B=B[:,cols],S=ports["S"][rows],Y=train,mask=mask[sel],
                    centers=centers,shape=np.asarray((side,side)),k0=np.asarray(k),kernel0=kernel,
                    lower=np.asarray(0.),upper=np.asarray(20.),delta=np.asarray(.15*np.linalg.norm(train)),
                    loss=np.asarray(0.),m_init=np.zeros(side**2),measured=np.asarray(True),
                    source_ids=tx[cols],receiver_ids=rx[rows],tx_geometry=src[cols],rx_geometry=rec[rows],
                    radius=np.asarray(ports["radius"]),tx_kind=np.asarray("measured_cylindrical"))
        offline=dict(B=B,S=ports["S"],Y=np.where(np.isfinite(Y),Y,0),
                     source_ids=tx,receiver_ids=rx,tx_geometry=src,rx_geometry=rec,**masks)
        calibration=float(np.median([r["validation_relative"] for r in cal]))
        yield band,online,offline,calibration


def main():
    wall,cpu=perf_counter(),process_time()
    manifest=json.loads((DATA/"manifest.json").read_text())
    have={c["id"] for c in manifest["cases"]}
    cases=[]
    for m in SPECIMENS:
        ident=f"fresnel_2005_{m}__joint_2_4GHz_r01"
        case=dict(id=ident,group="fresnel",cluster=m,wall_cap_s=22.,
                  bands=list(FREQUENCIES),originals=[m+".exp@2GHz",m+".exp@4GHz"])
        if ident not in have:
            for band,on,off,calib in views(m):
                for kind,arrays in (("online",on),("offline",off)):
                    np.savez_compressed(DATA/kind/f"{ident}--{band}.npz",**arrays)
                print(ident,band,"empty validation",calib,flush=True)
            manifest["cases"].append(case)
        cases.append(case)
    (DATA/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    upper=[]
    with threadpool_limits(limits=1,user_api="blas"):
        for case in cases:
            base=HERE/"fresnel_low_upper_runs"/case["id"]
            if not (base/"dbim_tv.npz").exists():
                run_arm(case,"dbim_tv",base)
            m=load(base/"dbim_tv.npz")["selected_m"]
            bands=[]
            for f in case["bands"]:
                fname=f"{case['id']}--{f}.npz"
                op=Ports(load(DATA/"online"/fname))
                data=load(DATA/"offline"/fname)
                j,_,_,error=op.forward(m,incident=data["B"])
                y=data["S"]@j
                keys=("source_only","receiver_only","double")
                folds={k:float(np.sqrt(norm2((y-data["Y"])[data[k]])/norm2(data["Y"][data[k]])))
                       for k in keys}
                bands.append(dict(case=case["id"],group=case["group"],band=f,
                                  folds=folds,original_state_residual=error))
            qualified=all(max(x["folds"].values())<.9 and x["original_state_residual"]<1e-8
                          for x in bands)
            upper.extend(dict(qualified=qualified,scope="shared DBIM+TV physical preflight",**x)
                         for x in bands)
            print(case["id"],qualified,bands,flush=True)
            (HERE/"upper_fresnel_low.json").write_text(json.dumps(dict(
                rows=upper,wall_s=perf_counter()-wall,cpu_s=process_time()-cpu),indent=2)+"\n")


if __name__=="__main__":
    main()
