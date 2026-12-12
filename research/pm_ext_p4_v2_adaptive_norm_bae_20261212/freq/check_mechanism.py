"""Unit checks on a fictitious reciprocal trajectory unrelated to any DUT."""
from settings import np
from mechanism import evidence,real,rotate
def main():
    rng=np.random.default_rng(1009)
    for n in [2,4]:
        d=n*(n+1)
        y=rng.normal(size=(141,n,n))+1j*rng.normal(size=(141,n,n))
        y=.5*(y+y.swapaxes(1,2))
        mean=real(y[:,*np.triu_indices(n)])
        front=dict(mean=mean[:,None],factor=np.broadcast_to(np.eye(d)*1e3,(141,1,d,d)),valid=np.ones((141,1),bool))
        for shift in (-1,0,1):
            z=y[np.clip(np.arange(141)+shift,0,140)].copy()
            idx=np.array([1,30,90,139])
            a=np.deg2rad([15,-15,15,-15])
            z[idx]*=np.exp(1j*a)[:,None,None]
            r=evidence(front,z)
            assert r['shift']==shift and np.array_equal(np.flatnonzero(r['jump']),idx+shift)
            assert not r['drop'].any() and np.max(abs(r['phase'][idx+shift]-a))<1e-10
        q=evidence(front,y)
        assert not q['shift'] and not q['jump'].any() and not q['drop'].any()
    print('Passed phase rotation, missing edge, shift sign and null checks.')
if __name__=='__main__':main()
