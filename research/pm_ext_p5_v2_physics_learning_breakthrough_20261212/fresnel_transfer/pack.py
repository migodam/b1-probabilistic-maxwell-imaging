"""Append the job-order driver to the strict solver's input-only release."""
import argparse
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--online",type=Path)
    args=p.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    command = [sys.executable,"-B",str(HERE.parent/"fresnel_trajectory/pack.py"),str(args.dest)]
    if args.online:
        command += ["--online",str(args.online)]
    subprocess.run(command,check=True)
    with ZipFile(args.dest,"a",compression=ZIP_DEFLATED) as z:
        for leaf in ("transfer.py","coherent.py","post.py"):
            z.write(HERE/leaf,(HERE/leaf).relative_to(ROOT).as_posix())
        allow = {"online/calibration.json","online/fit_observation.txt"}
        allow |= {f"online/target-0{i}_{kind}.npz" for i in (1,3) for kind in ("fit","predict_keys")}
        allow |= {str((HERE.parent/f).relative_to(ROOT)) for f in
                  ("implicit.py","fresnel/pair.py","fresnel_strict/solver.py","fresnel_clock/replay.py","fresnel_trajectory/trajectory.py","fresnel_transfer/transfer.py","fresnel_transfer/coherent.py","fresnel_transfer/post.py")}
        allow |= {"research/port_maxwell_gpu_fresnel_20261207/refine/"+f
                  for f in ("fresnel_dbim.py","kernel3.py")}
        assert len(z.namelist()) == len(allow) == 16 and set(z.namelist()) == allow
    print("Online-only packet |",len(allow),"members |",args.dest.stat().st_size,"bytes")


if __name__=="__main__":
    main()
