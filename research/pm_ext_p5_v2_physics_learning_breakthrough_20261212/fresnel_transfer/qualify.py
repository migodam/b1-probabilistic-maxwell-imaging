"""Verify each forecast archive without labels, then issue one two-instance receipt."""
from pathlib import Path
from datetime import datetime
import argparse
import sys
from contextlib import nullcontext

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"fresnel_strict"
CLOCK=HERE.parent/"fresnel_clock"
from contextlib import contextmanager
import audit as strict
from audit import packet,read,np
from coherent import SETTINGS

ROOT=strict.ROOT
BASE=ROOT/".artifacts"/HERE.parent.name/HERE.name
PLAN=read(HERE/"freeze.json")
ORDERS=("forward","reverse")
assert PLAN["orders"]["forward"]==list(map(list,strict.ORDER))
assert PLAN["orders"]["reverse"]==list(map(list,reversed(strict.ORDER)))
assert list(strict.ARMS)==PLAN["arms"]


@contextmanager
def ordering(tag):
    assert tag in ORDERS
    original=strict.ORDER.copy()
    try:
        if tag=="reverse":strict.ORDER.reverse()
        yield
    finally:
        strict.ORDER[:]=original


def write_manifest(work,files,dest):
    keys=[p.relative_to(work).as_posix() for p in sorted(files)]
    assert len(keys)==len(set(keys)) and all("private" not in n and "online" not in n and
        n.endswith((".json",".npz",".log")) and ".." not in n for n in keys)
    dest.write_text("".join(k+chr(10) for k in keys))


def check_metric(m,p,report):
    assert m["size"]==p["candidate_support"]
    assert m["n_keys"]==report["nfit"]
    assert 0<=m["assemble_s"]+m["syrk_s"]+m["audit_s"]<=m["total_s"]
    assert m["total_s"]+m["fraction_s"]<=p["seconds"]
    assert np.isfinite(m["trace"]) and m["trace"]>=0.
    assert m["active"]==(m["trace"]>0.)
    assert abs(m["basis_trace"]-int(m["active"]))<1.e-11
    assert abs(m["image_trace"]-1.)<1.e-6
    assert all(0<=m[k]<=PLAN["max_product_error"] for k in ("normal_error","trace_error","jv_error"))
    assert np.isfinite(m["proposal_pp_squared"]) and m["proposal_pp_squared"]>=-1.e-12
    if m["size"]:
        assert [q["mhz"] for q in m["tones"]]==sorted(set(range(4000,7251,250))-{5250})
        assert sum(q["rows"] for q in m["tones"])==m["n_keys"]
        assert max(q["relative_jv"] for q in m["tones"])==m["jv_error"]
        assert abs(sum(q["trace"] for q in m["tones"])-m["trace"])<1.e-10*max(1.e-30,m["trace"])
    assert len(m["steps"])==64
    for v in [*m["steps"],m["after_adam"],m["after_mass"]]:
        assert min(v.values())>=-1.e-11 and all(np.isfinite(t) for t in v.values())
        assert np.isclose(v["image"]+v["pp"],v["total"],rtol=1.e-12,atol=1.e-14)
    assert abs(m["after_adam"]["image"]-p["fit_weighted_mse"])<1.e-7*max(1.,p["fit_weighted_mse"])


def verify(work, tag):
    run=read(work/"transfer.json")
    assert run["order"]==tag and run["layout"]==PLAN["orders"][tag]
    assert all(run[k]==PLAN[k] for k in ("n","upper","prior","steps","seed","kernel","gradient_coefficient"))
    assert all(run[k]==PLAN[k]==v for k,v in SETTINGS.items())
    clock=read(work/"clock_sealed.json")
    base=read(work/"all_sealed.json")
    assert datetime.fromisoformat(PLAN["frozen_sgt"]).timestamp()<=base["start_epoch"]
    assert base["end_epoch"] <= clock["start_epoch"] <= clock["end_epoch"]
    with ordering(tag):
        reports,names=strict.verify(work)
    assert list(map(list,reports))==run["layout"]
    names.extend((work/"clock_sealed.json",work/"transfer.json"))
    for (t,a),(r,_) in reports.items():
        for event in r["fine"]["trace"]:
            for trial in event["trials"]:
                prior=trial.get("inr",trial.get("fixed"))
                if prior is None:
                    continue
                assert prior["coordinate"]==PLAN["prior"] and prior["upper"]==PLAN["upper"]
                assert (a in ("B","N") and prior["seed"]==PLAN["seed"] and prior["steps"]==64
                        and prior["kind"]=="coordinate_fraction") or (
                         a=="D" and prior["steps"]==0 and prior["kind"]=="fixed_fraction")
                assert ("metric" in prior)==(a=="B")
                if a=="B":check_metric(prior["metric"],prior,r)
                assert 0 <= prior["inner_seconds"] <= prior["seconds"]
                assert all(np.isfinite(v) for v in prior.values() if type(v) in (int,float))
                m,s,g,A=[prior[k] for k in ("mass","second","gradient2","amplitude")]
                assert min(m,s,g,A)>=0.
                amp=min(PLAN["upper"],(s+g*PLAN["gradient_coefficient"])/m) if m>0 else 0.
                assert abs(A-amp)<1.e-12
                assert 0<=prior["chi_prior_peak"]<=A and 0<=prior["chi_candidate_peak"]<=PLAN["upper"]
                assert 0<=prior["prior_full"]+prior["prior_edge"]<=prior["candidate_support"]<=1152
                assert abs(prior["prior_mass"]-m)<=1.e-11*max(1.,m)
                assert A*prior["candidate_support"]>=m-1.e-10
    states = [(t,a,j) for (t,a),(r,_) in reports.items() for j in range(1,r["primary_step"]+1)]
    assert len(states) == len(clock["traces"])
    checked = {}
    for (t,a,step),tr in zip(states,clock["traces"],strict=True):
        assert (tr["target"],tr["arm"],tr["step"]) == (t,a,step)
        r,post = reports[t,a]
        p = work/t/a
        if step == r["primary_step"]:
            assert tr["file"] == "primary.npz" and tr["extra"] is None
        elif step == post["common"]:
            assert tr["file"] == "common.npz" and tr["extra"] is None
        else:
            assert tr["file"] == f"tp{step:02d}.npz"
            signal = packet(p/tr["file"])
            assert set(signal) == {"keys","waveform"}
            assert np.array_equal(packet(p/"primary.npz")["keys"],signal["keys"])
            v = signal["waveform"]
            assert v.shape == (6561,) and np.iscomplexobj(v) and np.isfinite(v).all()
            ext = tr["extra"]
            assert ext["finite"] and ext["n"] == 6561 and ext["total_s"] >= ext["seconds"] > 0
            assert [l["f"] for l in ext["tones"]] == strict.TRIPLE
            assert all(l["n"] == 2187 and 0 <= l["max_residual"] <= PLAN["max_residual"]
                       and l["completed_s"] <= ext["total_s"] for l in ext["tones"])
            names.append(p/tr["file"])
        checked[t,a,step] = tr
    assert len(names) == len(set(names))
    assert all(fn.is_file() and fn.stat().st_size > 0 and not fn.is_symlink() for fn in names)
    assert "CLOCK SEALED" in (work/"run.log").read_text()
    return reports,checked,sorted(names)


def both(work,manifest=None):
    reports,traces,files={},{},[]
    for tag in ORDERS:
        records,steps,names=verify(work/tag,tag)
        reports[tag]=records
        traces[tag]=steps
        files.extend(names)
    assert len(files)==len(set(files))
    if manifest:
        write_manifest(work,files,manifest)
    return reports,traces,files


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=BASE)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.txt")
    a=p.parse_args()
    reports,traces,files=both(a.work,a.manifest)
    print("Verified",sum(map(len,reports.values())),"runs",sum(map(len,traces.values())),
          "accepted nonair states",len(files),"files")
