"""Verify each forecast archive without labels, then issue one two-instance receipt."""
from pathlib import Path
from datetime import datetime
import argparse
import sys
from contextlib import nullcontext
from polybox import SETTINGS
import moment_audit

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"fresnel_strict"
CLOCK=HERE.parent/"fresnel_clock"
sys.path.insert(0,str(CLOCK))
import seals as existing
from seals import np, strict, packet, read, reversed_order, write_manifest

ROOT=strict.ROOT
BASE=ROOT/".artifacts"/HERE.parent.name/HERE.name
PLAN=read(HERE/"freeze.json")
ORDERS=("forward","reverse")
assert PLAN["orders"]["forward"]==list(map(list,existing.FORWARD))
assert PLAN["orders"]["reverse"]==list(map(list,existing.REVERSE))


def ordering(tag):
    assert tag in ORDERS
    return reversed_order() if tag=="reverse" else nullcontext()


def verify(work, tag):
    run=read(work/"moments.json")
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
    names.extend((work/"clock_sealed.json",work/"moments.json"))
    for (t,a),(r,_) in reports.items():
        accepted=0
        for event in r["fine"]["trace"]:
            for trial in event["trials"]:
                accepted+=int(trial["accepted"])
                prior=trial.get("inr",trial.get("fixed"))
                assert (prior is not None)==("moment_file" in trial)
                if prior is None:
                    continue
                assert prior["coordinate"]==PLAN["prior"] and prior["upper"]==PLAN["upper"]
                assert (a=="B" and prior["seed"]==PLAN["seed"] and prior["steps"]==64
                        and prior["kind"]=="coordinate_fraction") or (
                         a=="D" and prior["steps"]==0 and prior["kind"]=="fixed_fraction")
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
                assert prior["parameters"]==(3745 if a=="B" else 0)
                path=work/t/a/trial["moment_file"]
                assert trial["moment_file"]==f"moment{event['step']:02d}_{trial['attempt']}.npz"
                assert trial["attempt"] in (0,1)
                moment_audit.audit(path,trial,accepted)
                names.append(path)
        assert accepted==r["primary_step"]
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
