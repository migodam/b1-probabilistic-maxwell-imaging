"""Instrument-side counterfactual replay only. No measured holdout accessed."""
from settings import SOURCE,coded,load_states,FIT_FREQS,np
def archive(name,snr):
    with np.load(SOURCE/'legal/design.npz') as d, np.load(SOURCE/'legal'/f'{name}.npz') as r:
        return d['codes'],r[f'coded_{snr}'],float(r[f'coded_sigma_{snr}'])
class Instrument:
    def __init__(self,name,snr,sigma):
        old,y,old_sigma=archive(name,snr)
        self.at=0
        with np.load(SOURCE/'vault'/f'{name}.npz') as v:
            self.s=v['fine_s'][:4,:16,:16]
            self.tol=v['tolerance']
            self.e=(y-v['coded_clean'])*(sigma/old_sigma)
            assert np.max(abs(self.clean(old)-v['coded_clean']))<1e-12
    def clean(self,codes):
        return np.stack([coded(s,load_states(codes,f,self.tol)) for s,f in zip(self.s,FIT_FREQS)])
    def read(self,codes):
        start=self.at
        self.at+=len(codes)
        assert self.at<=24
        return self.clean(codes)+self.e[:,start:self.at]
