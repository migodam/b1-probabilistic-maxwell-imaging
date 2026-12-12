"""Extract only the forecast archive and reconcile it against all three seals."""
import argparse
import re
from pathlib import Path
from zipfile import ZipFile
import seals


def receive(source, dest, manifest):
    with ZipFile(source) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        for n in z.namelist():
            assert n in {"device.json","primary_sealed.json","all_sealed.json","clock_sealed.json","run.log"} or re.fullmatch(
                r"target-0[13]/[BCD]/(strict\.json|diagnostic\.json|(coarse|fit|primary|common|step\d\d|held\d\d|tp\d\d)\.npz)",n)
            if (dest/n).exists():
                raise FileExistsError(dest/n)
        z.extractall(dest)
        reports, states, files = seals.verify(dest)
        assert sorted(z.namelist()) == [f.relative_to(dest).as_posix() for f in files]
        seals.write_manifest(dest,files,manifest)
    print("VERIFIED",len(reports),"arms",len(states),"states",len(files),"members")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--work",type=Path,default=seals.BASE)
    parser.add_argument("--manifest",type=Path,default=seals.HERE/"manifest.txt")
    args=parser.parse_args()
    receive(args.source,args.work,args.manifest)
