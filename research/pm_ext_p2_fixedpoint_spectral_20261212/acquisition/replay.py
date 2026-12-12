"""Regenerate new observations by approved solver schedule or all CPU blocks."""
from fine import *
import fine
from block import BlockFixture
from wide import WideBlock
from audit import check

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=INPUT)
    p.add_argument("--dest",type=Path,default=OUTPUT.parent/"acquisition_replay")
    p.add_argument("--original-solvers",action="store_true",
                   help="Use the mixed CPU/MPS realization used to generate the archived data.")
    a=p.parse_args()
    for n in (24,32):
        run=prepare(a.source,a.dest,n)
        for parent in PARENTS:
            for freq in FREQUENCIES:
                solver=WideBlock if n==32 and parent=="hollow_cube" and freq==4.6 else BlockFixture
                if a.original_solvers and parent=="eccentric_core_shell":
                    if n==24 and freq<=3.6:
                        solver=CheckedFixture
                    if n==32 and freq<=3.0:
                        from gpu import ExtendedMPS
                        solver=ExtendedMPS
                fine.CheckedFixture=solver
                solve_one(run,n,parent,freq)
            generate(run,n,parent)
    check(a.dest,a.dest/"diagnostics")
