"""Post-exposure sensitivity of the 320 cells to the peak value. Same T4 limits."""
import sys
from pathlib import Path
import compare
import readout
from field import ROOT
# These aliases are process-local; the original phase fits remain untouched.
def run():
    alt=compare.A/'smallshift'
    alt.mkdir(parents=True,exist_ok=True)
    compare.A=readout.A=alt
    compare.ARMS['phase']=['VPD','Frozen']
    compare.DEFAULT_PEAK=1.5
    if sys.argv[1]=='fit':compare.main('phase')
    else:readout.grade('phase')
if __name__=='__main__':run()
