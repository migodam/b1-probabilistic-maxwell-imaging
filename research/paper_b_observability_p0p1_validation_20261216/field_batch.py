"""Aggregate the mesh families after their independent runs have been saved."""
from study import *
from spectra import refresh,fieldpath
from certificates import one
import matching,echoes
LEVELS=['RWG','L1','L2','L3','L2p','L4','C1','C2','C3','L2r','C2r']
def run(levels=LEVELS):
    start=time.time()
    for l in levels[1:]:
        while not all(fieldpath(n,l,f,bg).is_file() for n in ('S1','S2') for f in h.FS for bg in ('empty','sphere')):
            if 'wait' not in sys.argv or time.time()-start>5400:raise RuntimeError('Incomplete: '+l)
            time.sleep(6)
    refresh(levels)
    matching.match(levels)
    echoes.run(levels)
    for lev in levels:
        for bg in ('sphere','empty'):one(lev,bg)
    record('bounds.csv',[r for lev in levels for bg in ('empty','sphere') for r in one(lev,bg)])
if __name__=='__main__':run()
