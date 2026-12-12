"""Convolution check using independent random fields. Run on each SIMD backend."""
import study
from simd import source,fast,Fixture
from time import perf_counter
import numpy as np
def check():
    rng=np.random.default_rng(712)
    for f in (2.4,4.2):
        m=Fixture(12,f,held=True)
        a=(rng.standard_normal(m._B.shape)+1j*rng.standard_normal(m._B.shape)).astype(np.complex64)
        ref=source(m,a)
        b=fast(m,a)
        rel=np.linalg.norm(b-ref)/np.linalg.norm(ref)
        print(f,'relative',rel)
        assert rel<3.e-7
        for fn in (source,fast):
            tic=perf_counter()
            for i in range(12):fn(m,a)
            print(fn.__name__,(perf_counter()-tic)/12)
if __name__=='__main__':check()
