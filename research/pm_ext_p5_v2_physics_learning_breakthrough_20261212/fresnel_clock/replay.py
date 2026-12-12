"""Dedicated CPU repeat. The previous strict solver runs unchanged, in reverse job order."""
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fresnel_strict"))
import solver as frozen


def endpoints(base, online):
    """Price additional TP readouts only after all original diagnostics have closed."""
    sealed = frozen.read(base/"all_sealed.json")
    assert [tuple((q["target"], q["arm"])) for q in sealed["entries"]] == frozen.ORDER
    assert frozen.read(base/"primary_sealed.json")["entries"] == sealed["entries"]
    assert len(sealed["entries"]) == 6
    start = time.time()
    traces = []
    for target, arm in frozen.ORDER:
        out = base/target/arm
        r = frozen.read(out/"strict.json")
        post = frozen.read(out/"diagnostic.json")
        for item in r["fine"]["accepted"][1:]:
            step = item["step"]
            assert step > 0 and item["elapsed_s"] <= frozen.FIT and item["max_residual"] <= 1e-5
            extra = None
            if step == r["primary_step"]:
                source = "primary.npz"
            elif step == post["common"]:
                source = "common.npz"
            else:
                source = f"tp{step:02d}.npz"
                t0 = frozen.clock()
                cal = frozen.p.Calibration.load(online/"calibration.json")
                with frozen.np.load(online/f"{target}_predict_keys.npz", allow_pickle=False) as d:
                    design = d["keys"]
                with frozen.np.load(out/f"step{step:02d}.npz", allow_pickle=False) as trial:
                    x = trial["x"]
                extra = frozen.primary_wave(out,source,cal,design,x,t0)
                assert extra["finite"] and extra["n"] == 6561
                assert max(t["max_residual"] for t in extra["tones"]) <= 1.e-5
                frozen.p.release()
            assert (out/source).is_file()
            traces.append(dict(target=target,arm=arm,step=step,file=source,extra=extra))
        print("TRAJECTORY",target,arm,r["primary_step"],flush=True)
    frozen.emit(base/"clock_sealed.json", dict(start_epoch=start,end_epoch=time.time(),traces=traces))
    print("CLOCK SEALED",len(traces),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--online", type=Path, default=frozen.p.DEFAULT_ONLINE)
    args = parser.parse_args()
    if (args.work/"clock_sealed.json").exists():
        raise FileExistsError("All predictions have already been sealed.")
    frozen.ORDER.reverse()
    assert frozen.ORDER == [(t,a) for t,arms in (("target-03","CBD"),("target-01","DBC")) for a in arms]
    frozen.main()
    endpoints(args.work,args.online)


if __name__ == "__main__":
    main()
