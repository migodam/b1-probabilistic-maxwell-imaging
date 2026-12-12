"""Fit anonymous wave records. Shared screening, then matched arm-specific grid continuations."""
from grid import *
from geometry import metadata,render,lattice,derivative,FAMILIES,seeds,padvec
from wave import Waves

ARMS=('Geom-LM','Mesh-LM','Mesh-Soft','Mesh-Port')
FINE=22
PRIORS=(12,16,FINE)
def setup():
    grids={}
    for n in PRIORS:
        g=Compact(n)
        g.lat=lattice(n)
        grids[n]=g
    return grids
def field(p,g):
    family,values=p
    return render(family,values,g.lat,g.n)[0]

def warm(grids):
    start=clock()
    for n,g in grids.items():
        f,params=next(seeds())
        p=(f,tensor(params,t.float32))
        x=field(p,g)
        z=g.fields(x,4)
        g.ds(z)
        derivative(f,p[1],g.lat,n,metadata(f)[2])
    sync()
    return clock()-start

def select(rows,breadth,each=0):
    ranked=sorted(rows,key=lambda q:q[0])
    use=[]
    for f in FAMILIES:
        use.extend([r for r in ranked if r[1][0]==f][:each])
    used=[r[-1] for r in use]
    for r in ranked:
        if len(use)>=breadth:break
        if r[-1] not in used:
            use.append(r)
            used.append(r[-1])
    return sorted(use,key=lambda r:r[0])

class Run:
    def __init__(self,grids,bundle,ident,method,out,shared=0.):
        self.start,self.cstart=clock(),cpu()
        self.method=method
        self.grids=grids
        self.offset=shared
        self.ident=ident
        self.out=out
        self.soft=method in ARMS[-2:]
        self.mesh=method in ARMS[1:]
        self.load=method=='Mesh-Port'
        self.logs=[]
        self.scat=[]
        self.rc=[]
        self.stages=[]
        self.params=[]
        self.rejects=[]
        self.totstart=sum(g.total for g in grids.values())
        self.mvstart=sum(g.mvp for g in grids.values())
        data=bundle/(ident+'.npz')
        background=bundle/'design.npz'
        with np.load(data) as y,np.load(background) as b:
            self.codes=b['gamma']
            self.wave=Waves(None,y['coded_70'],float(y['coded_sigma_70']),self.codes[:4],b['background_s'][:4])
        self.input_hash=digest(data)
        self.design_hash=digest(background)
    def record(self,p,n,state,stage,j,branch,flag,**extra):
        w=self.wave
        f=w.physical(state)
        nf=len(state.e)
        sse=arr(t.sum(f.abs()**2,dim=1)).astype(float)
        raw=float(np.sqrt(sse.sum()*w.sigma**2/w.delta[:nf].sum()))
        normalized=np.sqrt(sse*w.sigma**2/w.delta[:nf])
        self.params.append(padvec(p[1]))
        self.scat.append(np.pad(state.S,((0,4-nf),(0,0),(0,0))))
        self.rc.append(np.pad(state.rcols,((0,4-nf),(0,0))))
        i=len(self.logs)
        rec=dict(i=i,family=p[0],n=n,nf=nf,stage=stage,step=j,branch=branch,accepted=bool(flag),
                 max_residual=float(state.residual),method=self.method,train=raw,normalized=normalized.tolist(),
                 sigma=float(np.sqrt(sse.sum()/(480*nf))),mode=state.mode,**extra)
        sync()
        rec.update(seconds=self.offset+clock()-self.start)
        self.logs.append(rec)
        return rec
    def evalp(self,p,n,nf,stage,branch,kind='origin'):
        x=field(p,self.grids[n])
        state=self.grids[n].fields(x,nf)
        row=self.record(p,n,state,stage,0,branch,True,kind=kind,nz=int((x>0).sum()))
        return row['train'],state
    def local(self,p,n,nf,cap,stage,branch,tau=0.,init_mu=.12,allowmesh=True):
        t0=clock()
        g=self.grids[n]
        tau=tau if self.soft else 0.
        w=self.wave
        f,v=p
        lo,hi,scale=metadata(f)
        raw,state=self.evalp(p,n,nf,stage,branch)
        best=(raw,v)
        if tau>0:w.prepare(g,self.load)
        w.g=g
        x=field(p,g)
        fresh=True
        stop='cap'
        mu=init_mu
        stable=0
        accepted=0
        checked=0
        lowfield=[]
        for j in range(cap):
            if fresh:
                tx=derivative(f,v,g.lat,n,scale)
                mismatch=None
                error=0.
                residual=None
                if self.mesh and allowmesh and n>12:
                    other=12 if n==16 else 16
                    aux=self.grids[other]
                    x2=field((f,v),aux)
                    otherstate=aux.fields(x2,nf)
                    mismatch=w.physical(state)-w.physical(otherstate)
                    error=float(t.linalg.vector_norm(mismatch)*w.sigma/np.sqrt(w.delta[:nf].sum()))
                    residual=float(otherstate.residual)
                    lowfield.append(residual)
                r,J,metric=w.tangent_small(x,state,tx,tau,mismatch)
                J=J*scale
                cost=float(r@r)
                H=J.mT@J
                grad=J.mT@r
                diag=H.diagonal().clone()
                damp=diag.clamp_min(.02*diag.mean()+1e-9)
                gradrel=float(t.max(t.abs(grad)/damp.sqrt())/math.sqrt(max(cost,1.)))
                if gradrel<1e-6:
                    stop='scaled_gradient'
                    break
            A=H.clone()
            A.diagonal().add_(mu*damp+1e-5)
            h=t.linalg.solve(A,-grad)
            h/=t.maximum(h.abs().amax(),tensor(1.))
            cand=(v+scale*h).clamp(lo,hi)
            h=(cand-v)/scale
            model=float((-2*grad-H@h)@h)
            if model<=0:
                mu*=5.
                fresh=False
                if mu>1e8:
                    stop='clip'
                    break
                continue
            if float(h.abs().amax())<1e-4:
                stop='xtol'
                break
            cx=field((f,cand),g)
            nz=int((cx>0).sum())
            if nz>.46*g.size:
                self.rejects.append(dict(stage=stage,step=j,branch=int(branch),reason='support_cap',nz=nz))
                mu*=5.
                fresh=False
                continue
            trial=g.fields(cx,nf)
            loss=w.reduced_cost(w.physical(trial),metric)
            gain=(cost-loss)/model
            ok=gain>1e-4 and np.isfinite(loss)
            rec=self.record((f,cand),n,trial,stage,j+1,branch,ok,kind='trial',nz=nz,tau=tau,
                      loss=loss,base=cost,damping=mu,grad=gradrel,gain=gain,mesh_error=error,mesh_residual=residual)
            checked+=1
            if rec['train']<best[0]:best=(rec['train'],cand)
            if ok:
                accepted+=1
                stable=stable+1 if (cost-loss)<1e-5*max(1.,cost) else 0
                x,v,state=cx,cand,trial
                mu=max(2e-6,mu*max(.34,1-(2*min(gain,1)-1)**3))
                if stable>=3:
                    stop='ftol'
                    break
            else:
                mu*=5.
                if mu>1e9:
                    stop='damping'
                    break
            fresh=ok
        rec=dict(stage=stage,branch=branch,family=f,n=n,nf=nf,checked=checked,accepted=accepted,
                 iterations=j+1,cap=cap,start_loss=raw,train=best[0],stop=stop,tau=tau,
                 aux_count=len(lowfield),max_aux=max([0.,*lowfield]),stage_s=clock()-t0,seconds=self.offset+clock()-self.start)
        self.stages.append(rec)
        print(self.ident,self.method,stage,branch,f,stop,accepted,'%.5f -> %.5f stage %.2fs total %.2fs'%(raw,best[0],rec['stage_s'],rec['seconds']),flush=True)
        return best[0],(f,best[1]),branch
    def screen(self):
        scores=[]
        for j,(f,v) in enumerate(seeds()):
            p=(f,tensor(v,t.float32))
            loss,_=self.evalp(p,12,2,'screen',j)
            scores.append((loss,p,j))
        seed=select(scores,12,3)
        print(self.ident,'seeds',[(round(r[0],3),r[1][0],r[-1]) for r in seed],flush=True)
        improved=[self.local(p,12,2,12,'low',j) for _,p,j in seed]
        kept=select(improved,5,1)
        return kept
    def fit(self,candidates):
        mid=[self.local(p,16,2,12,'middle',j,tau=6.) for _,p,j in candidates]
        second=[]
        for _,p,j in mid:
            raw,_=self.evalp(p,16,4,'screen4',j)
            second.append((raw,p,j))
        # Permit the initial screening winner and two alternatives to reach the fine grid.
        scored=[]
        for _,p,j in select(second,3):
            _,p,j=self.local(p,16,4,7,'middle4',j,tau=3.)
            raw,_=self.evalp(p,FINE,4,'fine_compare',j)
            scored.append((raw,p,j))
        best=select(scored,2)
        advanced=[self.local(p,FINE,4,12,'fine',j,tau=2.) for _,p,j in best]
        for _,p,j in select(advanced,1):
            _,p,j=self.local(p,FINE,4,18,'polish',j,tau=0.,init_mu=.04,allowmesh=False)
    def save(self,candidates=None):
        sync()
        total=clock()-self.start
        h=self.logs
        choice=None
        if candidates is None:
            choice=min((r['train'],r['i']) for r in h if r['n']==FINE and r['nf']==4)[1]
        d=dict(ident=self.ident,method=self.method,shared_s=self.offset,arm_s=total,paid_s=self.offset+total,
               cpu_s=cpu()-self.cstart,selected=choice,history=h,stages=self.stages,rejects=self.rejects,
               data_sha=self.input_hash,design_sha=self.design_hash,torch=t.__version__,device=t.cuda.get_device_name(),
               linear_systems=sum(g.total for g in self.grids.values())-self.totstart,
               fft_rhs=sum(g.mvp for g in self.grids.values())-self.mvstart,params_grid=PRIORS)
        if candidates is not None:d.update(kept=[(r[0],r[1][0],arr(r[1][1]).tolist(),r[-1]) for r in candidates])
        out=self.out/'runs'/(self.ident+'_'+self.method)
        write_npz(out.with_suffix('.npz'),params=np.stack(self.params),scat=np.stack(self.scat),
                  residuals=np.stack(self.rc),selected=np.int64(-1 if choice is None else choice))
        d['save_s']=clock()-self.start-total
        write_json(out.with_suffix('.json'),d)
        print('saved',self.ident,self.method,total,choice,flush=True)
        return d
