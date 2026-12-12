"""Extract only the forecast archive and reconcile it against all three seals."""
import argparse
import re
from pathlib import Path
from zipfile import ZipFile
import qualify


def receive(source, dest, order):
    with ZipFile(source) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        for n in z.namelist():
            assert n in {"device.json","primary_sealed.json","all_sealed.json","clock_sealed.json","moments.json","run.log"} or re.fullmatch(
                r"target-0[13]/[BCD]/(strict\.json|diagnostic\.json|(coarse|fit|primary|common|step\d\d|held\d\d|tp\d\d|moment\d\d_[01])\.npz)",n)
            if (dest/n).exists():
                raise FileExistsError(dest/n)
        z.extractall(dest)
        reports, states, files = qualify.verify(dest,order)
        assert sorted(z.namelist()) == [f.relative_to(dest).as_posix() for f in files]
    print("VERIFIED",len(reports),"arms",len(states),"states",len(files),"members")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--work",type=Path,default=qualify.BASE)
    parser.add_argument("--order",required=True,choices=qualify.ORDERS)
    args=parser.parse_args()
    receive(args.source,args.work/args.order,args.order)
