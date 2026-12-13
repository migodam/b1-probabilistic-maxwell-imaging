"""Run the manufacturing interventions without access to test targets. Simulator writes only active arrays to the inversion interface."""
import instrument as ins,sys
from invert import run
sets={'main':['primary']}
def one(arm,env,cal='empty'):
    ins.generate(ins.use(arm),env,'new')
    run(arm,env,'new','primary',cal,48)
if __name__=='__main__':
    for x in sys.argv[1:]:
        env,cal,arms=x.split(':')
        for arm in arms.split(','):one(arm,env,cal)
