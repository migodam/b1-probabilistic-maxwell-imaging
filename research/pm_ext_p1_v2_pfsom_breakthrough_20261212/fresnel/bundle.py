"""Pack one isolated protocol for a clean runtime; never ship held waveforms."""
from pathlib import Path
import argparse, json, zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/".artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed"
SPLIT = ROOT/".artifacts/pm_ext_p1_pfsom_20261212/fresnel/split"
SOURCE = ROOT/"research/port_maxwell_gpu_fresnel_20261207/refine"
TARGETS = ("target-01","target-03")
FILES = ("fresnel_dbim.py","run_fresnel_t4.py","gpu_backend.py","kernel3.py","batched_vie.py",
         "block_recycle.py","fourier_local.py")
ARMS = ("dbim","root")


def pack(protocol,destination):
    assert protocol in {"angles","main"}
    files = {s:SOURCE/s for s in FILES}
    files["bench_dyadic.py"] = SOURCE.parent/"bench_dyadic.py"
    for s in ("remote.py","profile_metric.py","check_metric.py"):
        files[s]=HERE/s
    for s in ("calibration.json","fit_observation.txt"):
        files["inputs/"+s]=OLD/s
    for target in TARGETS:
        if protocol=="angles":
            files["inputs/"+target+".npz"]=SPLIT/(target+".npz")
        else:
            for suffix in ("_fit.npz","_predict_keys.npz"):
                files["inputs/"+target+suffix]=OLD/(target+suffix)
    destination=Path(destination)
    destination.parent.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(destination,"x",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for member,path in files.items():
            data=path.read_bytes()
            if member.endswith(".py"):
                compile(data,member,"exec")
            z.writestr(member,data)
        info = dict(protocol=protocol,arms=ARMS,targets=TARGETS,files=list(files),
                    budget=210. if protocol=="main" else 20.)
        z.writestr("manifest.json",json.dumps(info,indent=2)+"\n")
    print(destination,protocol,len(files),"inputs verified and packaged")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol",choices=("angles","main"))
    p.add_argument("output",type=Path)
    a=p.parse_args()
    pack(a.protocol,a.output)
