"""Native end-to-end replay against the frozen NumPy controller, with wall and CPU times."""
from study import *
import ctypes,subprocess,gc,time,sys,platform
from time import perf_counter_ns,process_time_ns
def build():
    if sys.platform=='darwin':
        subprocess.run(['clang++','-O3','-ffast-math','-std=c++17','-dynamiclib',str(U/'hot.cpp'),'-o',str(W/'hot.dylib')],check=True)
    else:
        subprocess.run(['c++','-O3','-ffast-math','-std=c++17','-shared','-fPIC',str(U/'hot.cpp'),'-o',str(W/'hot.dylib')],check=True)

def ptr(x):return x.ctypes.data
class Native:
    def __init__(self,cache,snr,k,arm):
        self.buf=cache
        p=ctypes.c_void_p
        self.fn=ctypes.CDLL(str(W/'hot.dylib')).choose
        self.fn.restype=None
        self.fn.argtypes=[p]*10+[ctypes.c_int]*5+[ctypes.c_double]+[p]*5
        self.sg=base(snr,k)[1]
        self.mirror=int(arm in ('biased','hard'))
        self.hard=int(arm in ('sharp','hard'))
        fields=['atom','blank','energy','g','reg','pool',f'empty_{snr}_{k}']
        data=[cache[x] for x in fields]
        assert all(x.flags.c_contiguous and x.dtype==dt for x,dt in zip(data,
            (np.complex64,np.complex128,float,float,float,np.int64,np.int64)))
        self.const=tuple(map(ptr,data))
        self.out=[np.empty(4,np.int64),np.empty(48,np.uint8),np.empty(216),np.empty(4),np.empty(2)]
        self.refs=tuple(map(ptr,self.out))
    def call(self,y,ids,sigma):
        tic,pc=perf_counter_ns(),process_time_ns()
        n=y.shape[1]
        assert y.shape==(4,n,4,4) and y.dtype==np.complex128 and y.strides[1:]==(256,64,16)
        assert len(ids)==len(sigma) and ids.dtype==np.int64 and sigma.dtype==float
        assert n>=4 and n<=len(ids)<=20 and ids.strides==(8,) and sigma.strides==(8,)
        self.fn(*self.const,ptr(y),ptr(ids),ptr(sigma),n,len(ids),y.strides[0]//16,
                self.mirror,self.hard,self.sg,*self.refs)
        packet=self.out[1].tobytes()
        cpu=(process_time_ns()-pc)*1e-9
        wall=(perf_counter_ns()-tic)*1e-9
        return packet,self.out[0].copy(),self.out[2].copy(),self.out[3].copy(),wall,cpu,*self.out[-1]
def check(cache):
    ratios=[(cache['g']/cache['g'][cache[f'empty_{s}_{k}'][:4]].sum(0)).max() for s in SNRS for k in KS]
    assert max(ratios)<.353
    t=max(ratios)/(2+max(ratios))
    return max(ratios),2*t**19/(19*(1-t*t))
def replay(dest,loops):
    t0=time.perf_counter()
    cache=load(W/'cache.npz')
    ratio,tail=check(cache)
    setup=time.perf_counter()-t0
    out=[]
    packets=[]
    for a in sessions():
        if a[-1] in STATIC:continue
        z=load(legal(*a))
        if len(z['prefix']):packets.append((a,z,Native(cache,*a[1:])))
    gc.collect();gc.disable()
    for rep in range(loops):
        for a,z,ctrl in packets:
            for r,(i,j) in enumerate(zip(z['prefix'],z['committed'])):
                y=z['y'][:,:i]
                ids=z['pool_id'][:j]
                cmd,pick,p,gain,wall,cpu,loc,greedy=ctrl.call(y,ids,z['sigma'][:j])
                assert np.array_equal(pick,z['pool_id'][j:j+4]),(a,pick,z['pool_id'][j:j+4])
                assert cmd==z['codes'][j:j+4].astype('uint8').tobytes()
                pd=abs(p-z['posterior'][r]).max()
                gd=abs(gain-z['gain'][r]).max()
                assert max(pd,gd)<1.e-11
                out.append(dict(session=key(*a),arm=a[-1],k=a[2],rep=rep,round=r+1,prefix=i,committed=j,
                    wall_ms=wall*1e3,cpu_ms=cpu*1e3,locate_ms=loc*1e3,greedy_ms=greedy*1e3,
                    max_weight_delta=pd,max_gain_delta=gd))
    gc.enable()
    save_csv(dest,out)
    w=np.array([row['wall_ms'] for row in out])
    print('native',len(w),np.percentile(w,[0,50,95,99,100]),'miss',sum(w>=15),
          'max greedy',max(row['greedy_ms'] for row in out),'ratio',ratio,'tail',tail,'setup',setup)
if __name__=='__main__':
    build()
    replay(EV/(sys.argv[1] if len(sys.argv)>1 else 'native_replay.csv'),int(sys.argv[2]) if len(sys.argv)>2 else 1)
