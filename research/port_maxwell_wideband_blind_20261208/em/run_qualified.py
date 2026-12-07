"""Freeze access to scoring files while starting the four legal-data fits."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys


HERE = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE/"qualified")
    parser.add_argument("--out",type=Path,default=HERE/"predictions")
    parser.add_argument("--identifiers",nargs="+")
    args=parser.parse_args()
    data=args.data.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    paths = sorted((data/"legal").glob("*.npz"))
    wanted = args.identifiers or [path.stem for path in paths]
    if not wanted:
        raise SystemExit("No independently grid-qualified cases are available yet.")
    restrictions = (
        data/"sealed",
        HERE/"blind_data",
        HERE/"phantoms.py",
        HERE/"prepare_blind.py",
        HERE/"assemble_qualified.py",
        HERE/"__pycache__",
    )
    profile = ["(version 1)","(allow default)"]
    for path in restrictions:
        exact = "literal" if path.suffix else "subpath"
        profile.append(f"(deny file-read* ({exact} {json.dumps(str(path))}))")
    path = out/f"{os.getpid()}_legal_read.sb"
    path.write_text("\n".join(profile)+"\n")
    sandbox=shutil.which("sandbox-exec")
    if sandbox is None:
        raise SystemExit("This entry point enforces the sealed file boundary with macOS sandbox-exec.")
    command=[sandbox,"-f",str(path),sys.executable,str(HERE/"invert_blind.py"),
             "--data",str(data),"--out",str(out),"--identifiers",*wanted,
             "--chart","normalized","--stages","10:12","14:10","--seconds","240"]
    os.execv(sandbox,command)


if __name__=="__main__":
    main()
