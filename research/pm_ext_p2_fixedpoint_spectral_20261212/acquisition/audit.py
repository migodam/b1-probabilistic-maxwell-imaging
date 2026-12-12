"""Offline acquisition checks. Does not read or select any reconstruction."""
from fine import *
from contract import take_upper
import csv

def csv_save(dest, rows):
    if not rows:
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix(".tmp.csv")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)

def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def coords(wave,view):
    return wave.ravel() if view=="h1" else take_upper(wave)

def conservative_projection(x,k=12):
    # Exact overlap of piecewise-constant cells on the same physical box.
    n=len(x)
    i,j=np.arange(k)[:,None],np.arange(n)[None,:]
    P=np.maximum(0,np.minimum((i+1)*n,(j+1)*k)-np.maximum(i*n,j*k))/n
    assert np.allclose(P.sum(axis=1),1)
    y=np.einsum("ai,bj,ck,ijk->abc",P,P,P,x,optimize=True)
    assert abs(y.mean()-x.mean())<1.e-12
    return y

def load_record(folder,name,n):
    with np.load(folder/"legal/design.npz") as design:
        assert int(design["n"])==n//2 and int(design["n_truth"])==n
        codes=design["codes"]
        background=design["background_s"]
        assert np.array_equal(design["frequency_ghz"], FIT_FREQS)
        assert float(design["hold_frequency_ghz"])==FREQUENCIES[-1]
        assert np.allclose(design["gamma"],[load_states(codes,f) for f in FREQUENCIES])
    with np.load(folder/"legal"/f"{name}.npz") as pub:
        assert all(k.split("_")[0] in {"coded","fixed","ideal"} for k in pub)
        waves={"coded":pub["coded_70"]}
        sig={"coded":float(pub["coded_sigma_70"])}
    with np.load(folder/"vault"/f"{name}.npz") as z:
        x=z["x_fine"]
        assert x.shape==(n,n,n)
        assert np.array_equal(z["x_projected"],parent_grid(x))
        if name.endswith("_high"):
            assert x.max()==8. and x.min()==0.
        tolerance=z["tolerance"]
        truth=z["fine_s"]
        assert truth.shape==(5,18,18)
        for key in ["h1","h2"]:
            waves[key]=z[f"{key}_70"]
            sig[key]=float(z[f"{key}_sigma_70"])
        obs={key:z[f"{key}_clean"] for key in waves}
        blank={key:z[f"{key}_blank"] for key in ("h1","h2")}
        blank["coded"]=np.array([coded(s,load_states(codes,f,tolerance))
                                 for f,s in zip(FIT_FREQS,background)])
        for i,f in enumerate(FREQUENCIES):
            gamma=load_states(codes,f,tolerance)
            loaded=coded(truth[i,:16,:16],gamma)
            if i<4:
                assert np.allclose(loaded,obs["coded"][i],rtol=5e-13,atol=5e-14)
                assert np.allclose(held_probe_response(truth[i],gamma),obs["h1"][i],rtol=5e-13,atol=5e-14)
            else:
                assert np.allclose(loaded,obs["h2"],rtol=5e-13,atol=5e-14)
    if name.endswith("_high"):
        from release_fit import release_training
        if (folder/"checkpoints"/f"{name}_{FIT_FREQS[-1]:.2f}.npz").exists():
            release_training(folder,name[:-5])
    receipt=json.loads((folder/"vault"/f"{name}_audit.json").read_text())
    rows=[]
    assert len(receipt["true_solver"])==5
    for expected,row in zip(FREQUENCIES,receipt["true_solver"]):
        assert row["frequency"]==expected
        err=row["max_original_residual"]
        assert err < 1e-5 and abs(max(row["per_rhs_original_residuals"])-err)<1e-13
        led=row["ledger"]
        rows.append(dict(name=name,grid=n,f_GHz=expected,device="MPS" if led.get("mps_solve_calls",0)>0 else "CPU",
            solver=("block_Arnoldi" if led.get("block_width",0) else
                    "MPS_active" if led.get("active_dim",0) else "MPS_original" if led.get("mps_solve_calls",0)
                    else "CPU_expanded" if led.get("extended_gmres_rhs",0) else "CPU_original"),
            block_steps=led.get("block_iterations",0),block_dim=led.get("block_width",0),
            block_restart=led.get("block_restart",0),block_cycles=led.get("block_restarts",0),
            block_cpu_c128_rhs=led.get("block_cpu_c128_rhs",0),true_VIE_rel_max=err,impedance_reciprocity_rel=row["impedance_reciprocity"],
            norm_S16=row["max_singular_S16"],min_Hermitian_Z16=row["main_min_hermitian_z"],
            green_rhs=led["green_apply_rhs"],green_batches=led["green_apply_calls"],
            extended_gmres_rhs=led.get("extended_gmres_rhs",0),failed_parent_batches=led.get("failed_parent_batches",0),
            setup_s=led["fixture_setup_wall_s"],solve_s=led["solve_wall_s"],wall_s=row.get("wall_s",""),
            cpu_s=row.get("cpu_s",""),mps_audit_rhs=led.get("mps_cpu_c128_audit_rhs",0),
            mps_live_bytes=led.get("mps_peak_live_bytes_sampled",0)))
    clean={key:coords(obs[key],key) for key in waves}
    noise={key:coords(waves[key]-obs[key],key)/sig[key] for key in waves}
    bg={key:coords(blank[key],key) for key in waves}
    assert [len(clean[k]) for k in ("coded","h1","h2")]==[960,768,240]
    return dict(clean=clean,noise=noise,bg=bg,tolerance=tolerance,codes=codes,x=x,
                rows=rows,seconds=receipt["seconds"],measure=waves,sig=sig,terminal=truth)

def check(source,dest,partial=False):
    records={}
    details,paired,ids,summary,by_frequency=[],[],[],[],[]
    for name in (*TARGETS,*(k+"_high" for k in PARENTS)):
        for n in (24,32):
            folder=source if n==24 else source/"ref32"
            if partial and not all((folder/k/f"{name}.npz").exists() for k in ("vault","legal")):
                continue
            record=load_record(folder,name,n)
            records[name,n]=record
            details.extend(record["rows"])
            for key in ("coded","h1","h2"):
                family="pm_p2_3d_20261212"
                path=("ref32/" if n==32 else "")+("legal/" if key=="coded" else "vault/")+f"{name}.npz#{key}_70"
                parent_id=("pm_highres3d_20261211" if n==24 else "pm_highres3d_mps16_20261211")
                ids.append(dict(dataset=family,material=name,observation=f"{family}_{name}_n{n}_70_{key}",
                    source_id=f"{parent_id}_{name}_70_{key}" if name in TARGETS else "new",
                    role=("fit" if key=="coded" else "held") if n==24 else "mesh_only",
                    path=path,count=len(record["clean"][key])))
            rows=record["rows"]
            x=record["x"]
            summary.append(dict(name=name,n=n,fine_support=int(np.count_nonzero(x)),
                x_max=float(x.max()),x_mean=float(x.mean()),projected_x_max=float(parent_grid(x).max()),
                max_VIE=max(r["true_VIE_rel_max"] for r in rows),green_rhs=sum(r["green_rhs"] for r in rows),
                measured_wall_s=record["seconds"]))
            if name.endswith("_high"):
                base=records[name[:-5],n]
                assert np.array_equal(base["tolerance"],record["tolerance"])
                assert np.array_equal(base["x"]>0.,x>0.)
                for key in ("coded","h1","h2"):
                    assert np.max(np.abs(base["noise"][key]-record["noise"][key]))<1e-10
        if (name,32) not in records or (name,24) not in records:
            continue
        a,b=records[name,24],records[name,32]
        assert np.array_equal(a["tolerance"],b["tolerance"])
        assert np.array_equal(a["codes"],b["codes"])
        x24,x32=conservative_projection(a["x"]),conservative_projection(b["x"])
        assert np.allclose(x24,parent_grid(a["x"]))
        row={"name":name,"coarse12_material_rel":rel(x24,x32)}
        for j,f in enumerate(FREQUENCIES):
            freqrow=dict(name=name,f_GHz=f,S16_raw_rel=rel(a["terminal"][j,:16,:16],b["terminal"][j,:16,:16]))
            for key in (("coded","h1") if j<4 else ("h2",)):
                sl=slice(None) if key=="h2" else slice(j*len(a["clean"][key])//4,(j+1)*len(a["clean"][key])//4)
                w1,w2=a["clean"][key][sl],b["clean"][key][sl]
                q1,q2=a["bg"][key][sl],b["bg"][key][sl]
                by_frequency.append(dict(**freqrow,view=key,raw_rel=rel(w1,w2),
                    contrast_rel=rel(w1-q1,w2-q2),rms_noise_units=float(np.sqrt(np.mean(abs(w1-w2)**2)/2)/a["sig"][key])))

        for key in ("coded","h1","h2"):
            w1,w2=a["clean"][key],b["clean"][key]
            q1,q2=a["bg"][key],b["bg"][key]
            assert np.allclose(q1,q2,rtol=1e-12,atol=1e-14)
            assert np.max(np.abs(a["noise"][key]-b["noise"][key]))<1e-10
            row[key+"_raw_rel"]=rel(w1,w2)
            row[key+"_contrast_rel"]=rel(w1-q1,w2-q2)
            row[key+"_rms_noise_units"]=float(np.sqrt(np.mean(abs(w1-w2)**2)/2)/a["sig"][key])
        paired.append(row)
    for filename,rows in [("grid_frequency.csv",by_frequency),("frequency_audit.csv",details),("grid_effect.csv",paired),("observations.csv",ids),
                            ("grid_summary.csv",summary)]:
        csv_save(dest/filename,rows)
    print(f"{len(records)} observations sets, {len(details)} frequency references, {len(paired)} paired materials")
    for row in paired:
        print(row["name"]," ".join("%.5f"%row[k+"_contrast_rel"] for k in ("coded","h1","h2")))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=OUTPUT)
    p.add_argument("--dest",type=Path,default=HERE)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    check(args.source,args.dest,args.partial)
