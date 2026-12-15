"""Only noisy training packets and the nominal cavity enter this process."""
from cases import *
import sys,platform,resource,json,os
sys.path[:0]=[str(D/'source'),str(D/'source'/'vpd_evidence')]
from time import perf_counter
cold=perf_counter()
import numpy as np
import field
import compare as engine
from fast import System,DEVICE,sync,t
def machine():
    return dict(device=t.cuda.get_device_name() if DEVICE=='cuda' else platform.machine(),torch=t.__version__,cuda=t.version.cuda,py=platform.python_version(),numpy=np.__version__)
def solve(tags):
    (FOLD/'fit').mkdir(parents=True,exist_ok=True)
    print('machine',machine(),'startup',perf_counter()-cold,flush=True)
    # The training folder is the only external input passed to frozen compare.compute.
    engine.packet=lambda label,b: obs(b)
    old=None
    for b in ('II','III'):
        for tag in tags:
            for idx,key in enumerate(cases(tag)):
                if key.split('_')[1]!=b:continue
                methods=arms(tag);k=(idx+TAGS.index({'y60':'yee','yie':'yee','twin':'long'}.get(tag,tag)))%len(methods)
                if all(fit(key,m).exists() for m in methods):continue
                with np.load(obs(key)) as arr:
                    f=arr['f']; assert arr.files==['S','f','snr','q'] and arr['S'].shape==(3,6,16,16)
                field.L=np.array([1.24,.88,.82]) if tag=='long' else np.array([1.,1.075,.95])
                field.fc=1.49896229*np.linalg.norm(1/field.L[:2])
                if old!=tuple(f):
                    sync();start=perf_counter()
                    base=engine.calibrated(300,f,8)
                    backward=System.__new__(System);backward.__dict__.update(base.__dict__)
                    for a in ['G','B','D','alpha']:setattr(backward,a,getattr(base,a).flip(1))
                    backward.f=f[::-1].copy()
                    old=tuple(f);sync();setup=perf_counter()-start
                    print('setup',key,setup,flush=True)
                for m in methods[k:]+methods[:k]:
                    dest=fit(key,m)
                    if dest.exists():continue
                    if DEVICE=='cuda':t.cuda.reset_peak_memory_stats()
                    tr,details=engine.compute('bands',key,m,backward if m=='Reverse' else base)
                    sync()
                    peak=t.cuda.max_memory_allocated()/1e6 if DEVICE=='cuda' else 0.
                    t0=perf_counter()
                    tmp=dest.with_suffix('.tmp.npz');tr.save(tmp)
                    meta=dict(**machine(),gpu_mb=peak,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024),setup=setup,
                         **{s:v.cpu().tolist() for s,v in details.items()})
                    meta.update(io=perf_counter()-t0,wall=tr.wall)
                    dest.with_suffix('.json').write_text(json.dumps(meta))
                    tmp.replace(dest)
                    print('fit',key,m,len(tr.log),tr.stop[0],round(tr.wall,4),int(peak),flush=True)
                    setup=0.
                    del tr,details
if __name__=='__main__':solve(sys.argv[1:] or TAGS)
