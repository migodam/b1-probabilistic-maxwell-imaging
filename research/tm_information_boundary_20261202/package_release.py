"""Package source, independent acquisitions, compressed field factors and saved runs."""
from __future__ import annotations

import argparse
from io import BytesIO
import os
from pathlib import Path
import subprocess
import tarfile

import numpy as np

from experiment_io import ARTIFACT, HERE, SIZES, SPECIMENS, prefix


STUDY = HERE.name
BASE = f"research/{STUDY}"
ART = f".artifacts/{STUDY}"


def inject_file(archive, source, name):
    archive.add(source, arcname=name, recursive=False)


def add_tree(archive, source, name, allow):
    if not source.is_dir():
        return
    for p in sorted(source.rglob("*")):
        if p.is_file() and allow(p):
            inject_file(archive,p,f"{name}/{p.relative_to(source).as_posix()}")


def main_inputs(tar, artifact):
    add_tree(tar,artifact/"online",f"{ART}/online",lambda p:p.suffix==".npz")
    add_tree(tar,artifact/"heldout",f"{ART}/heldout",lambda p:p.suffix==".npz")
    add_tree(tar,artifact/"audit",f"{ART}/audit",lambda p:p.suffix in {".npz",".json",".csv"})
    add_tree(tar,artifact/"logs",f"{ART}/logs",lambda p:p.suffix==".json")
    main={prefix(s,d) for s in SPECIMENS for d in SIZES}
    for path in sorted((artifact/"truth").glob("tm*.npz")):
        if path.stem in main:
            continue
        with np.load(path) as arrays, BytesIO() as buffer:
            np.savez_compressed(buffer,**{key:arrays[key] for key in arrays.files
                                          if key not in {"tx_total","rx_total"}})
            member=tarfile.TarInfo(f"{ART}/truth/{path.name}")
            member.size=buffer.tell()
            buffer.seek(0)
            tar.addfile(member,buffer)




def code_and_results(tar, study):
    base_clone=study.parents[1]
    solver=base_clone/"research/mimo_invfree_cie_20261201/fine_forward.py"
    if not solver.is_file():
        raise FileNotFoundError(solver)
    inject_file(tar,solver,"research/mimo_invfree_cie_20261201/fine_forward.py")
    for p in sorted(study.iterdir()):
        if p.is_file() and p.suffix in {".py",".md",".csv",".png",".npz",".json",".txt",".html",".css"}:
            inject_file(tar,p,f"{BASE}/{p.name}")
    for folder in ("results","figures","astra_restarts"):
        add_tree(tar,study/folder,f"{BASE}/{folder}",lambda p:p.suffix in {".csv",".png",".npz",".json"})


def phys_factors(tar, artifact):
    for s in SPECIMENS:
        for d in SIZES:
            p=artifact/"truth"/f"{prefix(s,d)}.npz"
            inject_file(tar,p,f"{ART}/truth/{p.name}")


def outputs(tar, study):
    for folder in ("baseline_results","oracle_results","relay_results","relay_fast_results","relay_direct_results"):
        add_tree(tar,study/folder,f"{BASE}/{folder}",
                 lambda p:(p.suffix in {".json",".npz",".csv"} and "supplemental_dispatch" not in p.parts
                           and p.stat().st_size>0))


def write_zstd(path, build):
    pending=path.with_name(path.name+".part")
    with pending.open("wb") as f:
        process=subprocess.Popen(["zstd","-3","-T2","-q"],stdin=subprocess.PIPE,stdout=f)
        try:
            with tarfile.open(fileobj=process.stdin,mode="w|") as archive:
                build(archive)
        finally:
            process.stdin.close()
            status=process.wait()
        if status:
            raise OSError(f"zstd exited with code {status}")
    os.replace(pending,path)
    print(f"{path.name} {path.stat().st_size/1024**2:.1f} MiB",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact",type=Path,default=ARTIFACT)
    p.add_argument("--study",type=Path,default=HERE)
    p.add_argument("--out",type=Path)
    p.add_argument("--only",action="append",choices=("source-and-acquisition","main-truth-field-factors","sealed-trajectories"))
    a=p.parse_args()
    output=a.out or a.artifact/"delivery"
    output.mkdir(parents=True,exist_ok=True)
    def primary(archive):
        code_and_results(archive,a.study)
        main_inputs(archive,a.artifact)
    for key,func in (("source-and-acquisition",primary),
                     ("main-truth-field-factors",lambda ar:phys_factors(ar,a.artifact)),
                     ("sealed-trajectories",lambda ar:outputs(ar,a.study))):
        if not a.only or key in a.only:
            write_zstd(output/f"tm-boundary-{key}.tar.zst",func)


if __name__=="__main__":
    main()
