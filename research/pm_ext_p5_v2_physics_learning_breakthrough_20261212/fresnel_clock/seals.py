"""Structural and physical audit before any measurement is opened."""
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"fresnel_strict"
sys.path.insert(0,str(OLD))
import audit as strict
from audit import np, packet, read

BASE = strict.ROOT/".artifacts"/HERE.parent.name/HERE.name
PLAN = read(HERE/"freeze.json")
FORWARD = tuple(strict.ORDER)
REVERSE = tuple(reversed(FORWARD))
assert list(map(list, REVERSE)) == PLAN["order"]


@contextmanager
def reversed_order():
    # The original code imports ORDER by reference. Mutate its contents only here.
    assert tuple(strict.ORDER) == FORWARD
    strict.ORDER[:] = REVERSE
    try:
        yield
    finally:
        strict.ORDER[:] = FORWARD


def verify(work):
    clock = read(work/"clock_sealed.json")
    base = read(work/"all_sealed.json")
    assert datetime.fromisoformat(PLAN["frozen_sgt"]).timestamp() <= base["start_epoch"]
    assert base["end_epoch"] <= clock["start_epoch"] <= clock["end_epoch"]
    with reversed_order():
        reports, names = strict.verify(work)
    assert tuple(reports) == REVERSE
    names.append(work/"clock_sealed.json")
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


def write_manifest(work,files,dest):
    keys = [p.relative_to(work).as_posix() for p in sorted(files)]
    assert not any("private" in k or "online" in k or k.endswith(".exp") for k in keys)
    dest.write_text("".join(k+"\n" for k in keys))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=BASE)
    p.add_argument("--manifest",type=Path)
    a=p.parse_args()
    reports,rows,files=verify(a.work)
    if a.manifest:
        write_manifest(a.work,files,a.manifest)
    print(f"Verified {len(reports)} complete receipts, {len(rows)} accepted states, {len(files)} files")
    for (t,b),(r,_) in reports.items():
        print(t,b,"eligible",r["eligible"],"total",round(r["total_s"],3),"step",r["primary_step"])
