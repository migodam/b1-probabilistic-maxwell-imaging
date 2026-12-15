"""All-voxel PEC solves for A4. Keep reciprocal dyads in packed blocks.

Only storage is compressed. Factor a new dense loaded Maxwell matrix per
frequency and check each solution against the full complex-double operator.
"""
from types import SimpleNamespace
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from resolution import fld,FREQ,Q,LARGE,FINE,data,read8,meta
from optimizer import Trial,standard,rt,ct,t,sync,DEVICE,M

class Dyad:
    def __init__(self,raw,drive_only):
        n=len(raw)-18
        self.n=n
        b=ct(np.ascontiguousarray(raw[:n,n:]))
        z=ct(raw[n:,n:]+np.eye(18)/3)
        c=1j*fld.H0*t.linalg.inv(ct(np.eye(M))-1j*fld.H0*z[:M,:M])
        h=b[:,:M]@c
        B=b+h@z[:M]
        D=z+z[:,:M]@c@z[:M,:]
        self.B=B[:,:M].contiguous() if drive_only else B
        self.D=D[:M,:M].contiguous() if drive_only else D
        self.rows=[]
        # The triangle stores upper rectangular strips, including diagonal blocks.
        # Copy and update the strips independently to bound peak storage.
        block=384
        for j in range(0,n,block):
            s=slice(j,min(j+block,n))
            r=ct(np.ascontiguousarray(raw[s,j:n]))
            r.addmm_(h[s],b[j:,:M].mT)
            self.rows.append((s,r))

    def dense(self):
        A=t.empty((self.n,self.n),dtype=t.complex128,device=DEVICE)
        for s,r in self.rows:
            A[s,s.start:]=r
            A[s.stop:,s]=r[:,s.stop-s.start:].mT
        return A

    def field(self,X):
        # Work in the complete cubic voxel domain. No admissible voxel is dropped.
        n=self.n
        G=self.dense()
        rhs=self.B[:,:M]
        A=t.empty((n,n),dtype=t.complex64,device=DEVICE).mT
        for s,_ in self.rows:
            A[s]=-G[s]*X.mT
        A.diagonal().add_(1.)
        lu,piv,info=t.linalg.lu_factor_ex(A,check_errors=False)
        del A
        w=t.linalg.lu_solve(lu,piv,rhs.to(t.complex64)).to(t.complex128)
        scale=rhs.abs().square().sum(0)
        for k in range(5):
            residual=rhs-w+G@(X*w)
            err=(residual.abs().square().sum(0)/scale).max().sqrt()
            if k>0 and float(err)<=3.e-8:break
            if k<4:
                w.add_(t.linalg.lu_solve(lu,piv,residual.to(t.complex64)))
        if int(info) or not float(err)<1.e-7:
            raise ArithmeticError(('unverified column',int(info),float(err)))
        return w,err,k

def assemble(n,drive_only=True):
    cores=[]
    f=FREQ[:-1] if drive_only else FREQ
    for j,raw in enumerate(fld.cavity(n,Q,f=f,level=0)):
        cores.append(Dyad(raw,drive_only))
        del raw
        print('core',n,j,flush=True)
    return SimpleNamespace(n=n**3,nf=len(f),f=f,cores=cores,
        alpha=ct(fld.loss(f))[None,:,None,None], G=None,
        B=t.stack([c.B for c in cores])[None],
        D=t.stack([c.D for c in cores])[None])

def fields(sy,x):
    assert tuple(x.shape)==(1,sy.n)
    X=x.repeat_interleave(3,-1)[:,None,:,None]*sy.alpha
    waves=[];errs=[];iters=[]
    for j,core in enumerate(sy.cores):
        w,err,k=core.field(X[0,j])
        waves.append(w);errs.append(err);iters.append(k)
    W=t.stack(waves)[None]
    U=sy.D[...,:,:M]+sy.B.mT@(X*W)
    return SimpleNamespace(x=x,X=X,W=W,sys=sy,error=t.stack(errs).max().view(1),
            T=U[...,:M,:M],all_T=U,corrections=iters)

class Full(Trial):
    def test(self,x):
        st=fields(self.task.sys,x)
        print('fine',len(self.log),'correct',max(st.corrections),
              'elapsed %.2f'%(perf_counter()-self.t0),flush=True)
        return st

def large(out,n):
    # This averaging uses each algorithm's own selected estimate, never the truth.
    from objects3 import project
    save=out/('fit%d'%n)
    save.mkdir(parents=True,exist_ok=True)
    order=[(k,m) for j,k in enumerate(LARGE) for m in FINE[j:]+FINE[:j]]
    pending=[(k,m) for k,m in order if not (save/(k+'_'+m+'.npz')).exists()]
    if not pending:return
    sync();start=perf_counter()
    sy=assemble(n)
    sync();setup=perf_counter()-start
    (save/'machine.json').write_text(json.dumps(dict(**meta(),setup=setup)))
    print(meta(),'n',n,'setup',setup,flush=True)
    for key,method in pending:
        path=save/(key+'_'+method+'.npz')
        if DEVICE=='cuda':t.cuda.reset_peak_memory_stats()
        sync();start=perf_counter()
        task=standard(sy,data(out,[key]))
        parent=read8(out,key,method)
        warm=project(parent['x'],n).reshape(1,-1)
        tr=Full(task,cap=180.)
        tr.x=tr.x0=rt(warm)
        tr.entered=start
        tr.run('DBIM',tv=.0016,plan=[(0.,0.,sy.nf,12)])
        tr.save(save/'writing.npz')
        (save/'writing.npz').replace(path)
        peak=t.cuda.max_memory_allocated()/1.e6 if DEVICE=='cuda' else 0.
        print('sealed',path.name,round(tr.wall,3),tr.stop[0],len(tr.log),'peak MB',peak,flush=True)
        del tr,task

def compare_assembly():
    # No specimen data are needed for this nonuniform test pulse.
    n=2
    x=np.linspace(.3,7.,n**3)
    sy=assemble(n,False)
    state=fields(sy,rt(x[None,:]))
    dense=np.array([fld.solve(c,x,a)[0] for c,a in
                    zip(fld.build(n,Q,f=FREQ),fld.loss(FREQ))])
    discrepancy=np.max(np.abs(dense-state.all_T[0].cpu().numpy()))
    print('all-column residual',float(state.error.max()),'max port discrepancy',discrepancy)
    assert float(state.error.max())<1.e-7 and discrepancy<1.e-7

if __name__=='__main__': compare_assembly()
