"""Two-band by two-resolution diagnostic on the four previously exposed objects."""
import argparse
from functools import lru_cache
import json
from time import perf_counter, process_time
from b_acquire import KINDS, CASES, FREQ, RUN, HERE, Fixture, ensure_design, volume, sweep, contract
import numpy as np

NARROW = (2.4,3.,3.6,4.2,4.6)
FACTORS = RUN / "checks" / "factor"
OLD = HERE.parents[1] / ".artifacts" / "pm_ext_p8_causal_loewner_debye_20261212" / "b"


@lru_cache(maxsize=5)
def empty_s(f):
    # Empty impedance is independent of VIE grid spacing and input material.
    return Fixture(12,f,held=True).background_S


def original(case,data,destination):
    original = OLD / "vault" / f"{case}.npz"
    if not original.exists():
        return False
    with np.load(original) as prior:
        for key in ("theta24","theta12","mask24","roi24"):
            np.testing.assert_array_equal(data[key],prior[key])
        assert prior["fine_s"].shape==(5,18,18) and prior["coarse_s"].shape==(5,18,18)
        audits = json.loads((original.parent / f"{case}_audit.json").read_text())
        for i,f in enumerate(NARROW):
            for kind,source in (("fine","fine"),("coarse","projected")):
                path=destination/f"{case}_{kind}_{i}.npz"
                if path.exists():
                    continue
                old = audits["solver"][i][source]
                assert old["frequency_ghz"]==f
                report = dict(case=case,frequency=f,kind=kind,device="reused",n=old["n"],
                              wall_s=0.,cpu_s=0.,ledger={},max_original_residual=old["max_original_residual"])
                contract.write_npz(path,s=prior[kind+"_s"][i],blank=empty_s(f),
                                   audit=json.dumps(report))
    return True


def run_factor(n,band,device):
    t,c=perf_counter(),process_time()
    directory=FACTORS/f"{n}_{band}"
    directory.mkdir(parents=True,exist_ok=True)
    codes=ensure_design()
    frequencies = NARROW if band=="narrow" else FREQ
    data={case:volume(case,n,frequencies) for case in CASES[:4]}
    reused=[]
    if n==24 and band=="narrow":
        reused=[case for case in data if original(case,data[case],directory)]
    sweep(data,frequencies,n,codes,directory,device)
    summary=dict(n=n,band=band,device=device,reused=reused,wall_s=perf_counter()-t,cpu_s=process_time()-c)
    with (directory/"runs.jsonl").open("a") as fp:
        fp.write(json.dumps(summary)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part",choices=("low","high"),required=True)
    p.add_argument("--device",choices=("cpu","mps"))
    args=p.parse_args()
    if args.part=="low":
        for band in ("narrow","wide"):
            run_factor(24,band,args.device or "cpu")
    else:
        run_factor(32,"narrow",args.device or "mps")
