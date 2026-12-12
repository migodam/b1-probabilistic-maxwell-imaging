"""Extend the block Arnoldi basis on the final 32-cubed hollow-cube holdout."""
import fine
from fine import *
from block import BlockFixture

class WideBlock(BlockFixture):
    restart_override = 110

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path,default=OUTPUT/"wide32")
    a=p.parse_args()
    fine.CheckedFixture=WideBlock
    solve_one(a.dest,32,"hollow_cube",4.6)
