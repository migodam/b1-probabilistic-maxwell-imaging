"""Persist public, target-independent empty device data only. No wave files."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from ports import *
from gpu import CUDAFixture
def key(n,freq,what):
    return J/'temp/bank'/f'{n}_{round(1000*freq)}_{what}.npy'
def assemble():
    t=clock();cost=[]
    (J/'temp/bank').mkdir(parents=True,exist_ok=True)
    for n in (12,24):
        for f in (FIT_FREQS if n==12 else FREQUENCIES):
            t0=clock()
            a=Fixture(n,f,fine=(n==24),held=False)
            for k in ('_stencil','_B128'):
                arr=getattr(a,k)
                p=key(n,f,k)
                np.save(p,arr,allow_pickle=False)
                assert np.array_equal(np.load(p),arr)
            cost.append([n,float(f),clock()-t0])
    print('BANK',json.dumps(dict(seconds=clock()-t,records=cost)),flush=True)
class Bank(CUDAFixture):
    """No new field approximations. The exact same stencils and port basis."""
    def table(self,k):
        assert self.n in (12,24) and self.fine==(self.n==24) and not self.held
        return np.load(key(self.n,self.freq,k),allow_pickle=False)
    def _make_stencil(self):
        return self.table('_stencil')
    def _make_incident(self):
        if self.ports==16:return self.table('_B128')
        # Open probes are not driven. Always generate at the actual public receive ports.
        assert self.ports==2
        return super()._make_incident()
@lru_cache(None)
def fixed(n):
    return tuple(Bank(n,f,fine=(n==24),held=False) for f in FIT_FREQS)
if __name__=='__main__':assemble()
