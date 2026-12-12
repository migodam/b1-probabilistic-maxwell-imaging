"""Paired training with true port audit. Reads one legal packet at a time."""
from model import *
import argparse,time,hashlib
from scipy import linalg as la
from cie import cie
def sq(x):return float(np.vdot(x,x).real)
def passive(data):
    # Takagi singular value clipping via SVD nearest contraction, equal noise on ordered waves.
    u,s,vh=np.linalg.svd(sym(data))
    Y=sym((u*np.minimum(.999999,s)[:,None,:])@vh)
    assert np.linalg.svd(Y,compute_uv=False).max()<=1+1e-10
    return (Y-S0*np.eye(M))/GAIN
class Job:
    fit_type=Fit
    def __init__(self,packet,method,budget):
        self.t0=perf_counter();self.cpu=time.process_time()
        self.budget=budget
        self.method=method
        with np.load(packet) as z:
            assert z.files==['data']
            self.op=self.fit_type(z['data'])
        self.hash=hashlib.sha256(packet.read_bytes()).hexdigest()
        self.O=self.op.true
        if method=='Fisher':self.O=passive(self.op.obs)
        self.rows=[];self.xs=[];self.best=np.inf;self.best_id=None
        self.D=graph();self.prior=(self.D.T@self.D+.05*np.eye(N**3))
        self.x0=np.full(N**3,.025)
        self.base=self.op.physical(self.x0*0)
        self.denom=sq(self.base-self.op.obs)
        self.i,self.j=np.triu_indices(M)
        self.tinit=self.elapsed()
    def elapsed(self):return perf_counter()-self.t0
    def audit(self,x,stage,h,count,merit,accepted,**kw):
        # Raw matched-port calculation and original residual check are mandatory.
        t=perf_counter()
        loss,cert=self.audit_loss(x)
        sec=self.elapsed()
        good=sec<=self.budget
        changed=good and loss<self.best
        ix=len(self.rows)
        if changed:self.best=loss;self.best_id=ix
        self.xs.append(x.copy())
        self.rows.append(dict(index=ix,stage=stage,h=float(h),nf=count,audit_s=perf_counter()-t,
            sec=sec,cpu=time.process_time()-self.cpu,init_s=self.tinit,budget=self.budget,
            accepted=int(accepted),in_time=int(good),improved=int(changed),
            train=np.sqrt(loss),best=np.sqrt(self.best),merit=merit,peak=float(x.max()),**cert,**kw))
        return good
    def audit_loss(self,x):
        v=(x@self.op.v).reshape(self.op.k,self.op.k)
        T,F,cert=evaluate(FREQ[:-1],self.op.lam,v,check=True)
        return sq(S0*np.eye(M)+GAIN*T-self.op.obs)/self.denom,cert
    def observations(self,x,h,count):
        obs=virtual(self.O[:count],h)
        blank=self.op.calc(x*0,count,h)
        scale=1./np.sqrt(max(sq(blank-obs),1e-16))
        return obs,scale,np.tile(np.sqrt(1.+(self.i!=self.j)),count)*scale
    def solve(self,program,penalty=.002,seed=None):
        x=self.x0 if seed is None else seed
        for stage,(h,count,limit) in enumerate(program,1):
            lam=.015
            obs,scale,wi=self.observations(x,h,count)
            beta=6. if stage==1 else 1.
            if self.method=='CIE':
                scale=1/max(norm(cie(self.op,x*0,count,obs,beta,False)),1e-12)
            lamreg=(penalty[stage-1] if isinstance(penalty,list) else penalty)
            reg=self.prior*(lamreg/(N**3*25))
            stall=0;reason='max'
            def build(x,deriv=False):
                if hasattr(self,'soft_state') and stage<6:
                    return self.soft_state(x,count,h,stage,reg,deriv)
                if self.method=='CIE':
                    z=cie(self.op,x,count,obs,beta,deriv)
                    diff=(z[0] if deriv else z).ravel()*scale
                else:
                    z=self.op.calc(x,count,h,deriv)
                    diff=((z[0] if deriv else z)-obs)[:,self.i,self.j].reshape(-1)*wi
                merit=sq(diff)+x@(reg@x)
                if deriv:
                    J=z[1]*scale if self.method=='CIE' else z[1]*wi[:,None]
                    J=np.concatenate((J.real,J.imag),axis=0)
                    g=J.T@np.r_[diff.real,diff.imag]+reg@x
                    return merit,g,J.T@J+reg
                return merit
            for j in range(limit):
                loss,g,H=build(x,True)
                if j==0 and not self.audit(x,stage,h,count,loss,True,lam=lam,reason='start'):return
                free=(x>1e-12)|(g<0)
                free&=(x<12-1e-12)|(g>0)
                idx=np.flatnonzero(free)
                HH=H[np.ix_(idx,idx)]
                d=max(H.diagonal().max(),1e-15)
                # Bound-truncated tangent, with projected descent as a fallback.
                HH.flat[::len(HH)+1]+=lam*d
                delta=np.zeros_like(x)
                delta[free]=-la.solve(HH,g[free],assume_a='pos',check_finite=False)
                p=np.clip(x+delta,0,12)-x
                if p@g>=0:p=np.clip(x-g/d,0,12)-x
                used=x+p
                new=build(used)
                accept=new<loss
                if accept:
                    x=used
                    lam=max(lam*.52,1e-9)
                    stall=(stall+1 if loss-new<=max(loss*1e-7,1e-13) else 0)
                else:lam*=6
                if stall>=3:reason='plateau'
                elif lam>1e8:reason='damping'
                elif norm(p)<1e-7:reason='small_step'
                else:reason='max' if j==limit-1 else ''
                if not self.audit(used,stage,h,count,new,accept,lam=lam,reason=reason):return
                if reason:break
    def finish(self,root):
        assert self.best_id is not None
        root.parent.mkdir(parents=True,exist_ok=True)
        save_csv(root.with_suffix('.csv'),self.rows)
        np.savez_compressed(root.with_suffix('.npz'),x=self.xs[self.best_id],xs=self.xs,
            idx=self.best_id,sha=self.hash,method=self.method)
        print(root.name,len(self.rows),self.best_id,round(self.elapsed(),3),round(np.sqrt(self.best),5),flush=True)
def program_for(method,steps):
    if method in ('DBIM','Fisher'):return [(H0,i,steps) for i in range(1,7)]
    if method=='Joint':return [(H0,6,6*steps)]
    if method=='Port':return [(h,6,steps) for h in np.geomspace(2.55,H0,6)]
    raise ValueError(method)
def run(packet,dest,method,budget,steps):
    j=Job(packet,method,budget)
    j.solve(program_for(method,steps))
    j.finish(dest/(packet.stem+'_'+method))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=BASE/'24'/'legal')
    p.add_argument('--dest',type=Path,default=BASE/'dev')
    p.add_argument('--steps',type=int,default=18)
    p.add_argument('--seconds',type=float,default=65.)
    p.add_argument('--methods',nargs='+',default=['DBIM','Fisher','Joint','Port'])
    p.add_argument('--cases',nargs='+',default=['shell_e09','hollow_e09'])
    args=p.parse_args()
    for name in args.cases:
        for method in args.methods:run(args.source/(name+'.npz'),args.dest,method,args.seconds,args.steps)




