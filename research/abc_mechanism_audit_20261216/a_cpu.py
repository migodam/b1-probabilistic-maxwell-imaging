"""Local CPU backend for the original 8^3 system and Trial.gn.
No truth or held channels are loaded in fit. 45 s callback prefixes and
a separately labelled equal-work extension use the very same trace."""
from a_paths import *
os.environ['ABC_A']=str(W)
from a_device import Pair,op,en,rt,ct,TV,setup,gpu,de,begin,OUT,details,cpu
from concurrent.futures import ThreadPoolExecutor
import time,resource
from scipy.linalg import lu_factor,lu_solve
from numpy.linalg import norm
import torch as t
t.set_num_threads(1)
threads=int(os.environ.get('A_CORES','4'))
pool=ThreadPoolExecutor(threads)
def field_solve(z):
    G,B,D,x,alpha=z
    # Remove identically zero source columns. Restore all components W
    # (including zero-current voxels) for material differentiation.
    v=np.repeat(x,3)*alpha
    b=B[:,:16]; nz=np.flatnonzero(x!=0)
    if not len(nz):return b.copy(),D[:,:16].copy(),0.,0
    if len(nz)<395:
        q=(nz[:,None]*3+np.arange(3)).ravel()
        mat=G[np.ix_(q,q)];v0=v[q];b0=b[q]
    else:q=None;mat=G;v0=v;b0=b
    H=np.multiply(-v0[:,None],mat.T,dtype=np.complex64).T
    H.flat[::len(H)+1]+=1.
    lu=lu_factor(H,overwrite_a=True,check_finite=False)
    def apply(r):
        return lu_solve(lu,r.astype('complex64',order='F'),overwrite_b=True,check_finite=False).astype(complex)
    wf=apply(b0)
    for it in range(3):
        wf+=apply((b0+mat@(v0[:,None]*wf))-wf)
        if q is None:w=wf
        else:
            src=np.zeros_like(b);src[q]=v0[:,None]*wf
            w=b+G@src;w[q]=wf
        src=v[:,None]*w
        error=(norm(w-G@src-b,axis=0)/norm(b,axis=0)).max()
        if error<3e-8:break
    assert error<1e-7
    return w,D[:,:16]+B.T@src,error,it+1
class Batch:
    def __init__(self,sy,x,acc=1):
        self.x=x;self.sys=sy;self.X=x.repeat_interleave(3,-1)[:,None,:,None]*sy.alpha
        ops=zip(sy.G[0].numpy(),sy.B[0].numpy(),sy.D[0].numpy(),sy.alpha.numpy().ravel())
        todo=[(g,b,d,u,a) for g,b,d,a in ops for u in x.numpy()]
        w,z,e,its=zip(*pool.map(field_solve,todo))
        def reshape(v):return np.stack(v).reshape(sy.nf,len(x),*np.shape(v[0])).swapaxes(0,1)
        self.W=ct(reshape(w));self.T=ct(reshape(z)[:,:,:16]);self.all=reshape(z)
        self.error=rt(reshape(e).max(1));self.its=max(its)
def fit():
    # cap extended for complete path only. Trial.gn never uses best, ix or
    # wall time for its search state. Reapply the native inclusive gate below.
    op.State=Batch
    en.packet=lambda _,s:W/'input/data/train'/(s+'.npz')
    en.Matched=Pair;en.dims=lambda _: (8,10,1e7)
    start=begin();sy=setup('II');st=time.perf_counter()-start
    for r in range(2):
        for m in (['VPD','Refresh'] if not r else ['Refresh','VPD']):
            Pair.refresh=m=='Refresh'
            out=OUT/('fit_'+name('II',r,m)+'.npz')
            if out.exists():continue
            c=time.process_time()
            tr,_=en.compute('bands',key('II',r),'VPD',sy)
            sec=time.process_time()-c
            io=time.perf_counter();tr.save(out);q=dict(np.load(out))
            paid=q['clock'][:,2]<=45
            idx=q['raw'][paid].argmin(0)
            q.update(cap=45,stop=np.array(['steps' if paid.all() else 'timeout']*3),x=q['states'][idx,np.arange(3)],idx=idx,train=q['raw'][idx,np.arange(3)],
                     best=np.minimum.accumulate(np.where(paid[:,None],q['raw'],np.inf),0))
            prefix=OUT/('prefix_'+name('II',r,m)+'.npz')
            np.savez_compressed(prefix,**{k:(v[:min(paid.sum()+1,len(paid))] if k in ['clock','states','raw','aux','error','best','tones'] else v) for k,v in q.items()})
            info=dict(**gpu(),wall=tr.wall,cpu=sec,setup=st,io=time.perf_counter()-io,threads=threads,paid=int(paid.sum()),prefix_stop=q['stop'][0],
                first_over_s=float(q['clock'][min(paid.sum(),len(paid)-1),2]))
            out.with_suffix('.json').write_text(json.dumps(info))
            print(out.name,info,flush=True);st=0
            del tr
    (OUT/'locked.json').write_text(json.dumps(sorted(p.name for p in OUT.glob('fit*.npz'))))
def hold_pair():
    assert len(json.loads((OUT/'locked.json').read_text()))==4
    st=time.perf_counter();sy=setup('II',True);print('pair prediction setup',time.perf_counter()-st,flush=True)
    for r,m in itertools.product(range(2),ctrl):
        k=name('II',r,m);out=OUT/('pred_'+k+'.npz')
        q=dict(np.load(OUT/('fit_'+k+'.npz')));first=dict(np.load(OUT/('prefix_'+k+'.npz')))
        # Include last shared prefix across both arms.
        n=min(json.loads((OUT/('fit_'+name('II',r,v)+'.json')).read_text())['paid'] for v in ctrl)
        idx=q['raw'][:n].argmin(0)
        x=np.stack([first['x'],q['states'][idx,np.arange(3)],q['x']])
        st=time.perf_counter()
        z=Batch(sy,rt(x.reshape(-1,512)))
        np.savez_compressed(out,T=z.all.reshape(3,3,7,18,16),error=cpu(z.error),x=x,idx=np.stack([first['idx'],idx,q['idx']]),n=n,wall=time.perf_counter()-st)
        print('pred',k,time.perf_counter()-st,flush=True)
    (OUT/'predictions.json').write_text(json.dumps(sorted(p.name for p in OUT.glob('pred*.npz'))))
if __name__=='__main__':
    for job in sys.argv[1:]:
        if job=='fit':fit()
        elif job=='pred':hold_pair()
        elif job=='archive':
            from a_recover import recover
            recover()
        else:raise ValueError(job)
