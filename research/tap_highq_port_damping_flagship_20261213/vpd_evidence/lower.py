"""Sensitivity for the two restricted sets, distinct from the prespecified eight arms."""
import sys
import challenge as job
job.OUT=job.A/'lower'
job.compare.DEFAULT_PEAK=1.5
job.cases={'six':(list(range(6)),['VPD','Frozen']),
           'four':([0,3,4,5],['VPD','Frozen'])}
if __name__=='__main__':job.run(sys.argv[1])
