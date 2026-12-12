"""Build the online-only input for a dedicated single-thread CPU runtime."""
from pathlib import Path
import argparse,sys,subprocess
from zipfile import ZipFile, ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--online",type=Path,default=None)
    a=p.parse_args()
    cmd=[sys.executable,"-B",str(HERE.parent/"fresnel"/"packet.py"),str(a.output)]
    if a.online:cmd+=["--online",str(a.online)]
    subprocess.run(cmd,check=True)
    with ZipFile(a.output,"a",compression=ZIP_DEFLATED) as bundle:
        source=HERE/"solver.py"
        bundle.write(source,source.relative_to(ROOT).as_posix())
        assert len(bundle.namelist())==11
