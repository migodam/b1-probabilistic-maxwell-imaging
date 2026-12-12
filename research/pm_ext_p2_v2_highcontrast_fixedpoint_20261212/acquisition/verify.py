"""Verify reference data, pairing and grid sensitivity without opening estimates."""
from collect import (OUTPUT, HERE, NAMES, NEW, LEGACY, FREQUENCIES, parts, folder,
                     filename, read_checkpoint, write_json, density)
from assemble import (OLD, VIEWS, draw_tolerance, draw_waves, checksum)
from audit import load_record, conservative_projection, csv_save, rel
from contract import ACTIVE, load_states
from physics import SIDE
import numpy as np
from scipy.ndimage import label
from pathlib import Path
import argparse
from collections import defaultdict
import json

PREFIX="pm_p2_v2_3d_20261212"
LABELS=("coded","h1","h2")

def impedance_replay(S,states):
    """Cross-check the passive-wave Schur elimination in impedance coordinates."""
    I=np.eye(16)
    assert np.all(S[:,16:]==0)
    Zp=2*np.linalg.solve(I-S[:16,:16],I)
    Z=Zp-I
    H=S[16:,:16]@Zp
    D=np.zeros((len(states),16,1),dtype=complex)
    D[:,np.setdiff1d(np.arange(16),ACTIVE),0]=states
    M=(1-D)*Z+(1+D)*I
    rhs=np.broadcast_to(2*I[:,ACTIVE],(len(states),16,len(ACTIVE)))
    current=np.linalg.solve(M,rhs)
    return ((Z-I)[ACTIVE]@current/2,H@current/2,
            float(np.linalg.cond(M).max()),float(np.max(np.abs(states))))

def geometry(kind,n):
    """Rebuild the independent midpoint fractions using the archived grid."""
    h=SIDE/n
    axis=(np.arange(n)+.5-n/2)*h
    points=np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),-1).reshape(-1,3)
    return density(points,h,kind).sum(axis=0).reshape((n,)*3)

def verify_record(path,name,n,shape):
    sub=folder(path,n)
    row=load_record(sub,name,n)
    _,peak=parts(name)
    assert np.array_equal(row["x"],shape*peak)
    rng,tol=draw_tolerance(name)
    assert np.array_equal(tol,row["tolerance"])
    with np.load(sub/"vault"/(name+".npz")) as priv, np.load(sub/"legal"/(name+".npz")) as pub:
        clean={k:priv[k+"_clean"] for k in VIEWS}
        ideal=priv["fine_s"][:4,:16,:16]
        assert np.array_equal(clean["ideal"],ideal)
        assert np.array_equal(clean["fixed"],ideal[:,ACTIVE][:,:,ACTIVE])
        online,private=draw_waves(rng,clean)
        assert set(online)==set(pub)
        assert set(private)|{"x_fine","x_projected","fine_s","tolerance","h1_blank","h2_blank"}==set(priv)
        for ref,actual in ((online,pub),(private,priv)):
            for k,v in ref.items():
                assert np.array_equal(v,actual[k]),(name,n,k)
    audit=json.loads((sub/"vault"/f"{name}_audit.json").read_text())
    assert audit["target"]==LEGACY.get(name,name)
    mutual=[]
    for i,(details,rec) in enumerate(zip(row["rows"],audit["true_solver"])):
        f=FREQUENCIES[i]
        resid=np.array(rec["per_rhs_original_residuals"])
        assert resid.shape==(18,) and np.all((resid>=0.)&(resid<1.e-5))
        L=rec["ledger"]
        assert rec["n_truth"]==n and L["original_audit_rhs"]==18
        assert abs(np.linalg.norm(row["terminal"][i,:16,:16],2)-rec["max_singular_S16"])<1.e-12
        states=load_states(row["codes"],f,row["tolerance"])
        b,h,cond,max_gamma=impedance_replay(row["terminal"][i],states)
        wave_error=rel(b,clean["coded"][i] if i<4 else clean["h2"])
        probe_error=rel(h,clean["h1"][i]) if i<4 else None
        assert wave_error<1.e-12 and (probe_error is None or probe_error<1.e-12)
        details.update(Z_replay_active=wave_error,Z_replay_H1=probe_error,
                       Z_loaded_cond=cond,max_gamma=max_gamma)
        details.update(source="new" if name in NEW else "P2",host=rec.get("cpu_model","Apple M4"),
                       reused=int(rec.get("reused_fixture",False)),rss_bytes=rec.get("peak_rss_bytes",""),
                       solve_rhs=L["forward_solve_rhs"],audit_rhs=L["original_audit_rhs"],
                       active_dim=L.get("active_dim",""),probe_rhs=0,probe_s=0.)
        if name in NEW:
            assert rec["device"]=="cpu"
            assert rec["name"]==name
            if filename(path,n,name,f).exists():
                x,s,_,r=read_checkpoint(path,n,name,f)
                assert r==rec and np.array_equal(row["x"],x) and np.array_equal(row["terminal"][i],s)
            if name.startswith("gap"):
                g=rec["gap_interaction"]
                assert g["green_rhs"]==36
                details.update(probe_rhs=g["green_rhs"],probe_s=g["seconds"])
                for key in ("sphere1_to_2","sphere2_to_1"):
                    raw=np.array(g[key+"_by_rhs"])
                    assert len(raw)==18 and np.isfinite(raw).all() and raw.min()<=g[key]<=raw.max()
                    mutual.append(dict(name=name,n=n,f_GHz=f,direction=key,ratio=g[key],ratio16=g[key+"_16"],
                                       rhs_min=raw.min(),rhs_max=raw.max(),shared_cells=g["shared_cells"]))
            assert L["green_apply_rhs"] == 18*(L["block_iterations"]+L["block_restarts"]+2)+details["probe_rhs"]
    return row,mutual

def mesh_row(a,b,key,sl=slice(None)):
    u,v=a["clean"][key][sl],b["clean"][key][sl]
    bu,bv=a["bg"][key][sl],b["bg"][key][sl]
    assert np.allclose(bu,bv,rtol=1e-12,atol=1e-14)
    assert a["sig"][key]==b["sig"][key]
    assert np.max(np.abs(a["noise"][key]-b["noise"][key]))<1e-10
    noise=np.sqrt(np.mean(abs(u-v)**2)/2)/a["sig"][key]
    return dict(raw_rel=rel(u,v),contrast_rel=rel(u-bu,v-bv),rms_noise_units=noise)

def resolution(data):
    """Three known amplitudes, known geometry and device, no reconstructed targets."""
    out=[]
    for name in NAMES:
        kind,peak=parts(name)
        levels=(6,9,12)
        for n in (24,32):
            query=data[name,n]
            other_n=32 if n==24 else 24
            library=[data[f"{kind}_e{e:02d}",other_n] for e in levels]
            for entry in library:
                assert np.array_equal(query["tolerance"],entry["tolerance"])
                assert np.array_equal(query["codes"],entry["codes"])
            for key in LABELS:
                y=query["clean"][key]
                scale=np.linalg.norm(y-query["bg"][key])
                distances=[np.linalg.norm(y-e["clean"][key])/scale for e in library]
                same=distances[levels.index(peak+1)]
                other=min(d for e,d in zip(levels,distances) if e!=peak+1)
                nearest=[e for e,d in zip(levels,distances) if d==min(distances)]
                out.append(dict(name=name,geometry=kind,known_geometry=1,known_device=1,clean=1,
                    grid=n,dictionary_grid=other_n,view=key,eps=peak+1,
                    d06=distances[0],d09=distances[1],d12=distances[2],same_eps_distance=same,
                    closest_other_distance=other,ratio=same/other,
                    nearest_eps="|".join(str(e) for e in nearest),
                    decision="tie" if len(nearest)>1 else "correct" if same<other else "wrong"))
    return out

def main(path,dest,old,partial):
    data={}
    templates={}
    rows=defaultdict(list)
    files={}
    for n in (24,32):
        run=folder(path,n)
        before=folder(old,n)
        design=run/"legal/design.npz"
        files[str(design.relative_to(path))]=checksum(design)
        if (before/"legal/design.npz").exists():
            assert checksum(design)==checksum(before/"legal/design.npz")
        for name in NAMES:
            if partial and not (run/"vault"/f"{name}_audit.json").exists():
                continue
            kind,peak=parts(name)
            if (kind,n) not in templates:
                templates[kind,n]=geometry(kind,n)
            d,mutual=verify_record(path,name,n,templates[kind,n])
            data[name,n]=d
            rows["frequency_audit"]+=d["rows"]
            rows["interaction"]+=mutual
            for role,ext in (("legal",".npz"),("vault",".npz"),("vault","_audit.json")):
                p=run/role/(name+ext)
                files[str(p.relative_to(path))]=checksum(p)
                if name in LEGACY:
                    q=before/role/(LEGACY[name]+ext)
                    if not q.exists(): q=before/role/(name+ext)
                    if q.exists(): assert checksum(p)==checksum(q)
            for key in LABELS:
                fn=run/("legal" if key=="coded" else "vault")/(name+".npz")
                orig=(f"pm_p2_3d_20261212_{LEGACY[name]}_n{n}_70_{key}" if name in LEGACY else "new")
                rows["observations"].append(dict(dataset=PREFIX,material=name,
                    observation=f"{PREFIX}_{name}_n{n}_70_{key}",source_id=orig,
                    role=("fit" if key=="coded" else "held") if n==24 else "mesh_only",
                    path=str(fn.relative_to(path))+"#"+key+"_70",count=len(d["clean"][key])))
            x=d["x"]
            midpoint=np.array([-.006,.013,-.007])
            idx=tuple(np.floor((midpoint/SIDE+.5)*n).astype(int))
            rows["grid_summary"].append(dict(name=name,n=n,fine_support=np.count_nonzero(x),x_max=x.max(),
                x_mean=x.mean(),projected12_max=conservative_projection(x).max(),
                components_chi030=label(x>=.30)[1],components_halfpeak=label(x>=x.max()/2)[1],
                gap_mid_fraction=(x[idx]/peak if kind=="gap" else ""),
                min_cells_per_wavelength=n/(SIDE*(4.6/3)*np.sqrt(peak+1)),
                max_VIE=max(q["true_VIE_rel_max"] for q in d["rows"]),
                green_rhs=sum(q["green_rhs"] for q in d["rows"]),probe_rhs=sum(q["probe_rhs"] for q in d["rows"]),
                measured_wall_s=d["seconds"],cpu_s=sum(q["cpu_s"] for q in d["rows"])))
    for name in NAMES:
        if (name,32) not in data or (name,24) not in data: continue
        a,b=data[name,24],data[name,32]
        assert np.array_equal(a["tolerance"],b["tolerance"])
        assert np.array_equal(a["codes"],b["codes"])
        x24,x32=conservative_projection(a["x"]),conservative_projection(b["x"])
        row=dict(name=name,coarse12_material_rel=rel(x24,x32))
        for key in LABELS:
            row.update({f"{key}_{k}":v for k,v in mesh_row(a,b,key).items()})
        rows["grid_effect"].append(row)
        for i,f in enumerate(FREQUENCIES):
            for key in (("coded","h1") if i<4 else ("h2",)):
                m=len(a["clean"][key])//4
                sl=slice(m*i,m*(i+1)) if i<4 else slice(None)
                rows["grid_frequency"].append(dict(name=name,f_GHz=f,view=key,
                    S16_raw_rel=rel(a["terminal"][i,:16,:16],b["terminal"][i,:16,:16]),**mesh_row(a,b,key,sl)))
    if not partial:
        rows["resolution"]=resolution(data)
        assert len(rows["resolution"])==54
        for key,num in (("observations",54),("grid_summary",18),("frequency_audit",90),("grid_effect",9),
                        ("grid_frequency",81),("interaction",60)):
            assert len(rows[key])==num,(key,len(rows[key]),num)
        assert len(files)==56
    for key,values in rows.items(): csv_save(dest/f"{key}.csv",values)
    write_json(dest/"files_sha256.json",files)
    print({k:len(v) for k,v in rows.items()})
    for row in rows["grid_effect"]:
        print(row["name"],*(f"{row[k+'_contrast_rel']:.3%}" for k in LABELS))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=OUTPUT)
    p.add_argument("--dest",type=Path,default=HERE)
    p.add_argument("--legacy",type=Path,default=OLD)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--check-hashes",action="store_true",help="Verify the released measurement bundle byte for byte")
    args=p.parse_args()
    if args.check_hashes:
        hashes=json.loads((HERE/"files_sha256.json").read_text())
        assert len(hashes)==56
        for artifact_name,expected in hashes.items():
            if checksum(args.source/artifact_name)!=expected:
                raise ValueError(f"Archive hash mismatch: {artifact_name}")
    main(args.source,args.dest,args.legacy,args.partial)
