"""Inversion using legal programmed-port data only. No offline scoring imports."""
from vie import *
from scipy import sparse

METHODS=('DBIM-LM','Fisher-VNA','FFT-CIE-I','Soft-Wave','Port-Wave')
def penalty(n):
    u=np.arange(n**3).reshape((n,)*3)
    shifted=[np.moveaxis(u,k,0) for k in range(3)]
    a,b=[np.concatenate([v[idx].ravel() for v in shifted]) for idx in [slice(None,-1),slice(1,None)]]
    D=sparse.coo_matrix((np.tile([-1.,1.],len(a)),(np.repeat(np.arange(len(a)),2),
                          np.column_stack((a,b)).ravel())),shape=(len(a),n**3))
    return tensor((.15*sparse.eye(n**3)+3*D.T@D).toarray(),t.float32)

class Problem:
    def __init__(self,g,target,method):
        self.g,self.target,self.method=g,target,method
        self.start,self.cstart=clock(),cpu()
        self.mv0=g.mvp
        self.fisher=method=='Fisher-VNA'
        self.soft=method in ('Soft-Wave','Port-Wave')
        self.loaded=method=='Port-Wave'
        design=LEGAL/'design.npz'
        with np.load(design) as a:
            self.codes=a['gamma'][:4]
            self.s0=a['background_s']
        pack=LEGAL/(target+'.npz')
        with np.load(pack) as a:
            self.y,self.sigma=a['coded_70'],float(a['coded_sigma_70'])
        self.delta=np.array([np.linalg.norm(take_upper(coded(s,c)-y))**2 for s,c,y in zip(self.s0,self.codes,self.y)])
        self.saved=dict(target=target,method=method,input_sha256=digest(pack),design_sha256=digest(design),
            device=t.cuda.get_device_name() if DEVICENAME=='cuda' else DEVICENAME,
            torch=t.__version__,curr_grid=g.n,history=[],stages=[])
        self.trajectory=[]
        self.scat=[]
        self.rcols=[]
        self.P=penalty(g.n)
        self.x0=tensor(np.full(g.size,.025),t.float32)
        self.network={}
        self.saved['read_s']=clock()-self.start
    def prepare_vna(self):
        stages=[]
        for i in range(4):
            z=fit_stage(self.s0[i],ACTIVE,self.codes[i],self.y[i],self.sigma,True,
                      max_nfev=180,selected_lambda=1/.06**2)
            stages.append(z)
        self.saved['network']=[{k:z[k] for k in ('seconds','cpu_seconds','stop','nfev','lambda',
            'sigma_max','rank','gauge_wave_relative_error','gauge_runner_up_gap','data_sse','gauge_branches')} for z in stages]
        self.network={k:np.array([z[k] for z in stages]) for k in ('S','fisher_whitener','gauge_signs','score_offset')}
        self.whit=tensor(self.network['fisher_whitener'],t.float32)
    def physical(self,state):
        nf=len(state.e)
        wave=np.stack([take_upper(coded(s,c)-y) for s,c,y in zip(state.S,self.codes,self.y)])
        return tensor(wave/self.sigma,t.complex64)
    def fisher_r(self,state):
        nf=len(state.e)
        diff=state.S-self.network['S'][:nf]
        d=tensor(diff[:,UPPER[0],UPPER[1]],t.complex64)
        return (self.whit[:nf]@realpair(d)[:,:,None]).squeeze(-1)
    def wave_gram(self,gamma=1.):
        g=self.g
        U=np.linalg.inv(np.eye(16)+g.z0) if self.loaded else np.zeros_like(g.z0)
        H=g.fa*g.b
        V=H.mH@t.linalg.inv(H@H.mH)
        GV=g.green(V.mT).mT
        BUCV=g.b.mT@tensor(U,t.complex64)
        self.U,self.V,self.GvV=U,V,GV-BUCV
        self.gamma=gamma
        self.Qscale=t.linalg.matrix_norm(V)**2/16
        self.saved['wave_basis']=dict(gamma=gamma,HV_error=float(t.linalg.matrix_norm(H@V-eye(16)).max()),
            rel_delta=float(t.linalg.vector_norm(BUCV)/t.linalg.vector_norm(GV)),
            scale=arr(self.Qscale).tolist())
    def whitener(self,x,state,tau):
        """Eliminate a free complex q in a loaded-current subspace with HV=I."""
        if not hasattr(self,'U'): self.wave_gram()
        nf=len(state.e)
        g=self.g
        chi=(x.repeat(3)[None,None]*g.alpha[:nf]).mT
        V=self.V[:nf]
        K=(V-chi*self.GvV[:nf])/(1-1j*self.gamma*chi)
        Q=(K.mH@K)/self.Qscale[:nf,None,None]+1e-4*eye(16)
        D=state.Z-g.z0[:nf]
        A=state.Q@(np.eye(16)+D@self.U[:nf])
        M=[]
        i,j=ACTIVE_UPPER
        for a,s,c in zip(A,state.S,self.codes):
            T=load_transfer(s,ACTIVE,c)
            W=T.transpose(0,2,1)@a
            m=W[:,i,:,None]*W[:,j,None,:]
            M.append((m+m.transpose(0,1,3,2)).reshape(-1,16,16))
        M=tensor(np.array(M),t.complex64)
        R=t.linalg.inv(Q)
        # Row-major q. Right multiplication of a coefficient row by Q^-1 ⊗ I
        # corresponds to Q^-T times its reshape, bilinear rather than sesquilinear.
        MR=(R.mT[:,None]@M).reshape(nf,-1,256)
        Cov=eye(240)+tau*(MR@M.reshape(nf,-1,256).mH)
        chol=t.linalg.cholesky(.5*(Cov+Cov.mH))
        return chol
    def tangent(self,x,state,tau):
        nf=len(state.e)
        ds=self.g.ds(state)
        if self.fisher:
            return self.fisher_r(state).reshape(-1), (self.whit[:nf]@realpair(ds)).flatten(0,1),None
        f=self.physical(state)
        jac=tensor(np.array([coded(s,c,derivative=True)[1] for s,c in zip(state.S,self.codes)])/self.sigma,t.complex64)@ds
        L=self.whitener(x,state,tau) if tau>0 else None
        if L is not None:
            f=t.linalg.solve_triangular(L,f[:,:,None],upper=False).squeeze(-1)
            jac=t.linalg.solve_triangular(L,jac,upper=False)
        return realpair(f).reshape(-1),realpair(jac).flatten(0,1),L
    def loss(self,x,state,L,reg):
        if self.fisher:
            f=self.fisher_r(state)
        else:
            f=self.physical(state)
            if L is not None: f=t.linalg.solve_triangular(L,f[:,:,None],upper=False)
        return float(t.sum(f.abs()**2)+reg*(x@(self.P@x)))
    def record(self,x,state,stage,accepted,**extra):
        nf=len(state.e)
        raw=self.physical(state)
        sse=float(t.sum(raw.abs()**2))
        v=float(x@(self.P@x))
        obj=.5*(sse+v)/NC
        i=len(self.trajectory)
        r=dict(i=i,stage=stage,nf=nf,accepted=bool(accepted),objective=obj,
            train_sigma=math.sqrt(sse/(480*nf)),
            train_delta=math.sqrt(sse*self.sigma**2/self.delta[:nf].sum()),
            max_residual=state.residual,mode=state.mode,mvp=state.mvp,penalty=v,
            peak=float(x.max()),nz=int((x>0).sum()),**extra)
        self.trajectory.append(arr(x).copy())
        self.scat.append(np.pad(state.S,((0,4-nf),(0,0),(0,0))))
        self.rcols.append(np.pad(state.rcols,((0,4-nf),(0,0))))
        sync()
        r.update(seconds=clock()-self.start,cpu_seconds=cpu()-self.cstart,cumulative_mvp=self.g.mvp-self.mv0)
        self.saved['history'].append(r)
        return r
    def finish(self,out,stop):
        sync()
        hd=self.saved['history']
        best=min([r for r in hd if r['nf']==4],key=lambda r:r['objective'])
        self.saved.update(seconds=clock()-self.start,cpu_seconds=cpu()-self.cstart,
            mvp=self.g.mvp-self.mv0,selected=best['i'],stop=stop)
        name=out/(self.target+'_'+self.method)
        write_npz(name.with_suffix('.npz'),trajectory=np.stack(self.trajectory),selected=best['i'],
            scat=np.stack(self.scat),residuals=np.stack(self.rcols),**self.network)
        self.saved['save_s']=clock()-self.start-self.saved['seconds']
        write_json(name.with_suffix('.json'),self.saved)
        print(self.target,self.method,'stop',stop,'total %.2f'%self.saved['seconds'],
              'selected',best['i'],'sigma %.3f'%best['train_sigma'],'delta %.4f'%best['train_delta'],
              'peak %.3f'%best['peak'],flush=True)
    def optimize(self,x,state,stage,nf,cap,mu,tau=0.,reg=1.,stable_req=3):
        if state is None or len(state.e)!=nf:
            state=self.g.fields(x,nf,state)
            self.record(x,state,stage,True,kind='switch')
        start=clock()
        recompute=True
        stable=0
        accepted=0
        stop='limit'
        for step in range(cap):
            if recompute:
                f,J,L=self.tangent(x,state,tau)
                H=J.mT@J+reg*self.P
                grad=J.mT@f+reg*(self.P@x)
                cost=float(f@f+reg*(x@(self.P@x)))
                diag=H.diagonal().clone()
                scale=diag.mean()
                diag=diag.clamp_min(.15*scale)
                pg=t.where(((x<=1e-7)&(grad>0))|((x>=12-1e-7)&(grad<0)),0,grad)
                grad_inf=float(t.max(t.abs(pg)/t.sqrt(diag)))/math.sqrt(max(1.,cost))
                if grad_inf<1e-6:
                    stop='scaled_gradient'
                    break
            from projected import consensus_qp
            dx=consensus_qp(H,grad,x,mu*diag)
            predicted=float((-2*grad-H@dx)@dx)
            relstep=float(t.linalg.vector_norm(dx)/(t.linalg.vector_norm(x)+1))
            if predicted<=0 or relstep<=1e-5:
                stop='nonpositive_model' if predicted<=0 else 'xtol'
                break
            z=(x+dx).clamp(0,12)
            trial=self.g.fields(z,nf,state)
            candidate=self.loss(z,trial,L,reg)
            gain=(cost-candidate)/predicted
            ok=gain>1e-4
            row=self.record(z,trial,stage,ok,kind='trial',ratio=gain,current_cost=cost,
                   candidate_cost=candidate,model_decrease=predicted,xtol=relstep,gtol=grad_inf,
                   step=step+1,mu=mu,tau=tau,reg=reg)
            if ok:
                accepted+=1
                stable=stable+1 if cost-candidate < 1e-5*max(1.,cost) else 0
                x,state=z,trial
                mu=max(1e-6,mu*max(.35,1-(2*min(gain,1)-1)**3))
                if stable>=stable_req: stop='ftol';break
            else:
                mu*=5
                if mu>1e10: stop='damping_limit';break
            recompute=ok
            if step%20==0:
                print(self.target,self.method,stage,step,'loss %.2f'%row['train_sigma'],
                    'peak %.3f'%row['peak'],'nnz',row['nz'],row['mode'],'elapsed %.1f'%row['seconds'],flush=True)
        self.saved['stages'].append(dict(stage=stage,nf=nf,cap=cap,steps=step+1,accepted=accepted,
            stop=stop,seconds=clock()-start,tau=tau,mu_end=mu))
        return x,state,mu
    def solve(self,out):
        x=self.x0
        state=self.g.fields(x,4)
        self.record(x,state,'initial',True,kind='initial')
        if self.fisher or self.method=='FFT-CIE-I':
            self.prepare_vna()
        if self.method=='FFT-CIE-I':
            return classic_cie(self,out,x,state)
        mu=.1
        for name,nf,cap,tau in [('f1',1,7,12.),('f2',2,9,12.),('f4',4,36,4.),('closer',4,getattr(self,'polish_steps',159),0.)]:
            x,state,mu=self.optimize(x,state,name,nf,cap,min(.3,mu),tau=tau if self.soft else 0.)
        self.finish(out,self.saved['stages'][-1]['stop'])

def box_qp(H,g,x,damp):
    """Primal bound-constrained damped GN with active-set corrections."""
    A=H.clone()
    A.diagonal().add_(damp)
    step=x.new_zeros(len(x))
    best=step
    value=x.new_zeros(())
    grad=g
    for k in range(4):
        active=((step+x<=1e-7)&(grad>0))|((step+x>=12-1e-7)&(grad<0))
        fixed=t.where(active,step,0)
        mask=(~active).float()
        system=A*mask[:,None]*mask[None,:]
        system.diagonal().add_(active*A.diagonal())
        chol,info=t.linalg.cholesky_ex(system)
        rhs=-(g+A@fixed)*mask
        delta=t.cholesky_solve(rhs[:,None],chol).ravel()
        step=(x+delta+fixed).clamp(0,12)-x
        grad=g+A@step
        v=(g+grad)@step
        best=t.where(v<value,step,best)
        value=t.minimum(value,v)
    fallback=(-g/A.diagonal()+x).clamp(0,12)-x
    scale=(-g@fallback/(fallback@(A@fallback)).clamp_min(1e-15)).clamp(0,1)
    return t.where(value<0,best,fallback*scale)

def classic_cie(prob,out,x,state):
    """Execute the original FFT-CIE-I iteration unchanged on the four virtual networks."""
    import cupy as cp
    from cie3d import CIEBlock,CIEStage,solve_cie3d
    g=prob.g
    blocks=[]
    def apply(i,adj=False):
        def green_op(w):
            u=t.from_dlpack(w).mT.reshape(16,-1,3).transpose(1,2).reshape(1,16,-1)
            factor=g.alpha[i].conj() if adj else g.alpha[i]
            y=g.green(u,start=i,adjoint=adj)[0]*factor
            res=y.reshape(16,3,-1).transpose(1,2).reshape(16,-1).mT.contiguous()
            return cp.from_dlpack(res)
        return green_op
    for i,f in enumerate(g.fixtures):
        S=prob.network['S'][i]
        D=2*np.linalg.inv(np.eye(16)-S)-np.eye(16)-f._Z0
        B=f._B128.transpose(2,3,4,1,0).reshape(-1,16)
        blocks.append(CIEBlock(cp.asarray(B,dtype=cp.complex64),cp.asarray(D,dtype=cp.complex64),
            cp.asarray(f.port_factor*f.alpha*B.T,dtype=cp.complex64),apply(i),apply(i,True),label=FIT_FREQS[i]))
    last=state
    stop=1000
    counter=0
    def audit(w,k):
        nonlocal last,counter
        counter=k['step']
        j=k['stage_step']
        if j in (1,2,4,8,16,32,64,stop) or j%50==0 or (k['coefficient_rms'] or 1.)<1e-3:
            z=t.from_dlpack(w).real.contiguous()
            last=g.fields(z,4,last)
            row=prob.record(z,last,'cie'+str(k['stage']+1),True,kind='audit',
                step=counter,inner=j,coefficient=k['coefficient_rms'])
            if j==1 or j%200==0:
                print(prob.target,'CIE',counter,'sigma %.2f'%row['train_sigma'],'coef',k['coefficient_rms'],flush=True)
    result=solve_cie3d(blocks,(g.n,)*3,stages=[CIEStage(3,6,6,stop),CIEStage(5,1,1,stop)],
        xp=cp,bounds=((0.,12.),(0.,0.)),initial=arr(x),dtype=cp.complex64,
        noise_relative=.10,coefficient_tol=1e-3,on_iterate=audit,return_currents=False)
    prob.saved.update(stages=result['stages'],cie_history=result['history'],cie_frequencies=result['frequencies'])
    prob.finish(out,result['stop'])

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--targets',nargs='+',choices=ALL,default=DEV)
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    parser.add_argument('--batch',choices=['dev1'],default='dev1')
    args=parser.parse_args()
    assert set(args.targets)<=set(DEV)
    start=clock()
    g=Grid()
    g.fields(tensor(np.full(g.size,.025),t.float32),4)
    for i in range(4): g.finite_matrix(i)
    _=box_qp(eye(g.size),tensor(np.ones(g.size),t.float32),tensor(np.ones(g.size),t.float32),tensor(np.ones(g.size),t.float32))
    sync()
    init=clock()-start
    print('initialization',init,flush=True)
    out=SYN/args.batch/'runs'
    for target in args.targets:
        for method in args.methods:
            name=out/(target+'_'+method+'.json')
            if name.exists():
                print('preserve',name)
                continue
            prob=Problem(g,target,method)
            prob.saved.update(init_s=init,source_sha256={p.name:digest(p) for p in (HERE/'search.py',HERE/'vie.py')})
            prob.solve(out)
if __name__=='__main__': run()
