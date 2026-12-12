"""Acquisition in a specified cohort, in an isolated work tree."""
from acquire import generate,ROOT
from run import bundle
import sys
if __name__=='__main__':
    which=sys.argv[1]
    assert which in ('fixed','fresh')
    generate(which)
    bundle(which)
