"""Optional exact padded FFT factorization. The unmodified SciPy solver is the reference."""
import ctypes,os,subprocess
from time import perf_counter
from settings import RUN,HERE,np
from physics import Fixture
from functools import lru_cache

def build():
    RUN.mkdir(parents=True,exist_ok=True)
    subprocess.run(['clang++','-O3','-ffp-contract=fast','-std=c++17','-dynamiclib',
                    str(HERE/'green12.cpp'),'-o',str(RUN/'green12.dylib')],check=True)

@lru_cache(None)
def operation():
    op=ctypes.CDLL(str(RUN/'green12.dylib')).apply12
    p=ctypes.c_void_p
    op.argtypes=[p,p,p,ctypes.c_int,p]
    op.restype=None
    return op

source=Fixture._apply_green
def fast(self,fields,*,kernel=None):
    if (kernel is not None or self.n!=12 or fields.dtype!=np.complex64 or len(fields)<4
        or fields.shape[1:]!=(3,12,12,12) or self.pad!=24):
        return source(self,fields,kernel=kernel)
    t=perf_counter()
    if not hasattr(self,'p7_kernel'):
        self.p7_kernel=np.ascontiguousarray(self._kernel.transpose(3,2,1,0)/np.float32(24**3))
        self.p7_work=np.empty((24,24,3,12,4),np.complex64)
        assert self.p7_kernel.dtype==np.complex64 and self.p7_work.ctypes.data%16==0
    v=np.ascontiguousarray(fields)
    out=np.empty_like(v)
    n=len(fields)//4*4
    self.ledger['green_apply_calls']+=1
    self.ledger['green_apply_rhs']+=n
    self.ledger['green_apply_padded_points']+=n*24**3
    operation()(v.ctypes.data,out.ctypes.data,self.p7_kernel.ctypes.data,n,self.p7_work.ctypes.data)
    self.ledger['fft_wall_s']+=perf_counter()-t
    if len(fields)>n:out[n:]=source(self,v[n:])
    return out

def activate():
    operation()
    Fixture._apply_green=fast

if __name__=='__main__':
    build()
    rng=np.random.default_rng(712)
    for f in (2.4,4.2):
        m=Fixture(12,f,held=True)
        a=(rng.standard_normal(m._B.shape)+1j*rng.standard_normal(m._B.shape)).astype(np.complex64)
        ref=source(m,a)
        b=fast(m,a)
        print('rel',np.linalg.norm(b-ref)/np.linalg.norm(ref))
        for func in (source,fast):
            start=perf_counter()
            for _ in range(25):func(m,a[:16])
            print(func.__name__,(perf_counter()-start)/25)
