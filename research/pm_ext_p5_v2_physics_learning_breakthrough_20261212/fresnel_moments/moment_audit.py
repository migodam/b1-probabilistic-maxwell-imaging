"""Check every real-data proposal without opening any measurement or nominal material."""
import numpy as np
from polybox import rows, SETTINGS

A=rows(24)
FORM=SETTINGS["monomials"]


def packet(path):
    with np.load(path,allow_pickle=False) as payload:
        return dict(payload)


def symmetric(h):
    x,y,z,u,v,w=h
    return np.array([[x,y,z],[y,u,v],[z,v,w]])


def norm(v):
    return float(np.linalg.norm(v))


def geometry(m):
    c=m[1:4]/m[0]
    return c,symmetric(m[4:])/m[0]-np.outer(c,c)


def metrics(z,b):
    """Normalized zeroth, first, and second moment changes plus physical displacements."""
    M=max(1.,z.sum())
    diff=A@(b-z).ravel()/M
    m=A@z.ravel()
    n=A@b.ravel()
    d_c=d_var=None
    if min(m[0],n[0])>0:
        c,p=geometry(m)
        d,q=geometry(n)
        d_c=80.*norm(d-c)
        d_var=80.**2*norm(q-p)
    return dict(**{"delta_"+name:float(val) for name,val in zip(FORM,diff,strict=True)},
                maximum=float(np.max(np.abs(diff))),mass=abs(diff[0]),first=norm(diff[1:4]),
                second=norm(symmetric(diff[4:])),centroid_shift_mm=d_c,covariance_change_mm2=d_var,
                displacement=norm(b-z),mass_total=n[0],peak=float(b.max()),minimum=float(b.min()),
                support=int(np.count_nonzero(b)),outside_z=int(np.count_nonzero(b[z==0])),
                outside_norm=norm(b[z==0]))


def sparse(u):
    x=np.zeros_like(u)
    f=np.flatnonzero(u.ravel()>=.02)
    i=f[np.argsort(-u.ravel()[f],kind="stable")[:768]]
    x.ravel()[i]=u.ravel()[i]
    return x


def audit(path,trial,accepted):
    q=trial.get("inr",trial.get("fixed"))
    x=packet(path)
    expected={"z","fraction","projected","dual"}
    complete=trial["moment_complete"]
    if complete: expected.update(["filtered","trial"])
    assert set(x)==expected
    assert all(a.shape==((10,) if key=="dual" else (24,)*3)
               and a.dtype==np.float64 and np.isfinite(a).all() for key,a in x.items())
    z,v,y,lm=[x[k] for k in ("z","fraction","projected","dual")]
    mask=z>0.
    assert all(0<=a.min()<=a.max()<=7. for a in (z,v,y))
    assert not (v[~mask].any() or y[~mask].any())
    assert np.count_nonzero(mask)==q["candidate_support"]
    assert trial["moment_save_s"]>=0 and q["seconds"]>=q["round6_s"]+q["projection_s"]>=0
    for name,val in [("mass",z.sum()),("prior_mass",v.sum()),("moment_mass",y.sum()),
                     ("chi_prior_peak",v.max()),("moment_peak",y.max()),("chi_candidate_peak",z.max()),
                     ("second",norm(z)**2),("displacement",norm(v-z)),
                     ("moment_displacement",norm(y-z)),("projection_distance",norm(y-v))]:
        assert np.isclose(q[name],val,atol=1.e-12,rtol=1.e-12),name
    cols=A[:,mask.ravel()]
    kkt=orth=None
    if q["constraint_converged"]:
        assert q["constraint_status"] in ("solved","empty")
        if cols.shape[1]:
            _,s,Vt=np.linalg.svd(cols,full_matrices=False)
            rank=int(np.count_nonzero(s>s[0]*SETTINGS["svd_relative"]))
            assert rank==q["constraint_rank"]
            orth=float(abs(Vt[:rank]@(y-z)[mask]).max())/max(1.,norm(z))
            kkt=float(abs(np.clip(v[mask]+cols.T@lm,0.,7.)-y[mask]).max())
            assert orth<5.e-12 and kkt<1.e-9
        else:
            assert not z.any() and not v.any() and not y.any()
            kkt=orth=0.
        assert max(q["constraint_row_error"],q["constraint_orthogonal_error"])<=SETTINGS["tolerance"]
    else:
        assert np.array_equal(y,z) and not lm.any()
    raw=float(abs(A@(y-z).ravel()).max())/max(1.,z.sum())
    assert raw<=1.01*SETTINGS["tolerance"]
    initial=norm(v-z)
    retained=norm(y-z)
    removed=norm(y-v)
    slack=initial**2-retained**2-removed**2
    if q["constraint_converged"]: assert slack >= -1.e-8*max(1.,initial**2)
    if complete:
        assert np.isclose(norm(x["filtered"]-z),trial["applied_prior_norm"],rtol=1.e-11,atol=1.e-12)
        x["clipped"]=np.clip(x["filtered"],0.,7.)
        assert np.array_equal(x["trial"],sparse(x["clipped"]))
    if trial["accepted"]:
        assert complete and trial["ntones"]==13
        assert np.array_equal(packet(path.parent/f"step{accepted:02d}.npz")["x"],x["trial"])
    stats=dict(status=q["constraint_status"],converged=q["constraint_converged"],
             rank=q["constraint_rank"],free=q["constraint_free"],iterations=q["constraint_iterations"],
             backtracks=q["constraint_backtracks"],gradient_fallbacks=q["constraint_gradient_fallbacks"],
             kkt_inf=kkt,orthogonal=orth,raw_max=raw,initial=initial,retained=retained,
             removed=removed,projection_slack=slack,
             retained_ratio=retained/initial if initial else None,
             removed_ratio=removed/initial if initial else None,complete=complete,
             accepted=trial["accepted"],accepted_step=accepted if trial["accepted"] else None,
             tones=trial.get("ntones",0),round6_s=q["round6_s"],projection_s=q["projection_s"],
             save_s=trial["moment_save_s"],generator_s=q["seconds"],filter_gain=trial.get("gain"),
             filtered_norm=trial.get("applied_prior_norm"),working_norm=trial.get("working_prior_norm"))
    return stats,x


def export_records(work,records,out):
    from compare import LABEL,export
    proposals,values=[],[]
    for tag,batch in records.items():
        for (t,a),(record,_) in batch.items():
            accepted=0
            for event in record["fine"]["trace"]:
                for trial in event["trials"]:
                    accepted+=int(trial["accepted"])
                    if "moment_file" not in trial:continue
                    path=work/tag/t/a/trial["moment_file"]
                    stats,states=audit(path,trial,accepted)
                    meta=dict(instance=tag,target=LABEL[t],arm=a,direction=event["step"],
                              attempt=trial["attempt"],source=path.name)
                    proposals.append(dict(**meta,**stats))
                    prev=states["z"]
                    for stage in ("fraction","projected","filtered","clipped","trial"):
                        if stage not in states: continue
                        b=states[stage]
                        values.append(dict(**meta,stage=stage,accepted=stats["accepted"],
                            accepted_step=stats["accepted_step"],complete=stats["complete"],
                            stage_change=norm(b-prev),**metrics(states["z"],b)))
                        prev=b
    export(out/"moments.csv",proposals)
    export(out/"drift.csv",values)
    return dict(proposals=len(proposals),projection_s=sum(r["projection_s"] for r in proposals),
        proposal_save_s=sum(r["save_s"] for r in proposals),
        projection_fallbacks=sum(not q["converged"] for q in proposals),
        completed_filters=sum(q["complete"] for q in proposals),
        accepted_proposals=sum(q["accepted"] for q in proposals),
        kkt_max=max((q["kkt_inf"] for q in proposals if q["converged"]),default=None),
        projected_moment_max=max(q["raw_max"] for q in proposals))
