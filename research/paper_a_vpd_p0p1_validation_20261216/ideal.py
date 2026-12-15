"""Open-basis high-accuracy truth. Shared nominal frequencies under edge errors."""
from design import *
from specimens import edges,material
from time import perf_counter as timer
from numpy.linalg import norm
import resource,platform
def acquire(tag,i):
    g='Y' if tag=='yie' else 'E' if tag in ('long','twin') else 'H'
    dest=D/'data/ideal'/f'{tag}_{g}{i:02d}.npz'
    if dest.exists():return
    start=timer()
    L=L1 if tag=='long' else edges({'yie':0.,'twin':0.,'ideal':0.,'edge02':.2,'edge05':.5}[tag])
    fc=freq(L1 if tag=='long' else L0);f=fc*R
    set_box(L)
    x=material(g,i);mask=x>0
    log=[];ts=[];empty=[]
    t=timer()
    for j,raw in enumerate(fld.cavity(16,300,f=f,mask=mask,level=1)):
        built=timer()
        T,res=fld.direct(raw,x[mask],1+.004j*fc/f[j])
        Z=raw[-18:,-18:]+np.eye(18)/3
        T0=Z[:,:16]@np.linalg.inv(np.eye(16)-.1j*Z[:16,:16])
        err=norm(T[:16]-T[:16].T)/norm(T[:16])
        passive=np.linalg.svd(fld.cal(T),compute_uv=False)[0]
        assert err<1e-8 and passive<1+1e-9
        ts.append(T);empty.append(T0)
        log.append([len(raw),res,err,passive,built-t,timer()-built])
        del raw
        t=timer()
    wall=timer()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)
    save(dest,T=ts,T0=empty,f=f,L=L,check=log,wall=wall,rss=rss,host=platform.machine())
    print(tag,i,round(wall,3),round(rss,2),len(ts),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for i in range(1,7):acquire(tag,i)
