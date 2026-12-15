"""Lock all methods, then predict all ports independently on the nominal 8³ grid.
The targets, noise and acquired H1 and H2 are not opened here."""
from cases import *
from design import set_box, L1,L0, freq, R, IX, fld, save
import numpy as np
import sys,json,platform,resource
from time import perf_counter
from fast import sync,State,System,t,rt,DEVICE
from invert import machine
def replay(tags):
    (FOLD/'replay').mkdir(exist_ok=True,parents=True)
    for tag in tags:
        for key in cases(tag):
            for m in arms(tag):assert fit(key,m).is_file(),(key,m)
    old=None
    for tag in tags:
        L=L1 if tag=='long' else L0
        set_box(L)
        if tuple(L)!=old:
            sync();t0=perf_counter()
            f=freq(L)*R
            all_cores=fld.build(8,300,f=f)
            sync();setup=perf_counter()-t0
            old=tuple(L)
        for key in cases(tag):
            j=IX[key.split('_')[1]]
            sync();start=perf_counter()
            sy=System([[all_cores[i] for i in j]],f[j])
            sync();assembly=perf_counter()-start
            for m in arms(tag):
                dst=FOLD/'replay'/fit(key,m).name
                if dst.exists():continue
                sync();start=perf_counter()
                if DEVICE=='cuda':t.cuda.reset_peak_memory_stats()
                with np.load(fit(key,m)) as p:
                    a=p['clock'][:,2]
                    ids=np.argmin(p['raw'][a<=45],axis=0)
                    assert np.all(ids==p['idx']) and np.array_equal(p['states'][ids,np.arange(3)],p['x'])
                    assert np.all(np.diff(a)>=0) and float(p['cap'])==45 and np.max(p['error'])<1.e-7
                    x=rt(p['x'])
                s=State(sy,x,2)
                pred=(sy.D[...,:,:16]+sy.B.mT@(s.X*s.W)).cpu().numpy()
                res=s.error.cpu().numpy()
                assert res.max()<=1e-7
                np.testing.assert_allclose(pred[:,:,:16],pred[:,:,:16].swapaxes(-1,-2),atol=1e-7)
                sync();wall=perf_counter()-start
                info=dict(**machine(),gpu_mb=t.cuda.max_memory_allocated()/1e6 if DEVICE=='cuda' else 0,assembly=assembly,setup=setup)
                save(dst,T=pred,error=res,wall=wall,meta=json.dumps(info))
                setup=assembly=0.;del s
            print('replay',key,flush=True)
            del sy
if __name__=='__main__':replay(sys.argv[1:] or TAGS)
