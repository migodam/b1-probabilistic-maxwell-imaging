"""Exposed transfer test on the reciprocal disk. P3-v2 scaled damping with a feasible chord."""
from sources import *
from calibration import _real_jacobian,_embed
from scipy.optimize import least_squares
from scipy.linalg import lstsq
from scipy.interpolate import interp1d
def clip(s):
    u,a,v=np.linalg.svd(sym(s))
    return sym((u*np.minimum(a,1-1.e-6))@v)
def step(solver,W,s,method='both',budget=18):
    n=len(s);i,j=solver.upper;w=np.where(i==j,1.,2**-.5)
    def residual(s):
        u=cy(s)
        return W@solver.rj(u)[0]
    damping=1e-5
    r=residual(s);loss=r@r;tries=0
    for tries in range(1,budget+1):
        if method=='both':
            eig,Q=np.linalg.eigh(np.eye(n)-s@s.conj().T)
            G=(Q*np.sqrt(np.maximum(eig,1e-9)))@Q.conj().T
            scale=(1-np.linalg.norm(s,2)**2)**2
        else:G=np.eye(n);scale=1.
        D=(G@(solver.basis*w[:,None,None]))@G.T
        A=np.linalg.inv(np.eye(n)+s)
        R=(-2*A@D@A)[:,i,j].T
        J=W@solver.rj(cy(s))[1]@_real_jacobian(R)
        h=lstsq(np.vstack([J,np.eye(J.shape[1])*np.sqrt(damping*scale)*np.linalg.norm(J)/np.sqrt(J.shape[1])]),np.r_[-r,np.zeros(J.shape[1])],lapack_driver='gelsy')[0]
        a,b=np.split(h,2);delta=np.einsum('k,kij->ij',a+1j*b,D)
        if np.linalg.norm(delta)<1.e-10:break
        trial=clip(s+delta);rr=residual(trial);L=rr@rr
        if L<loss:
            diff=loss-L;s=trial;loss=L;r=rr;damping=max(damping*.25,1e-13)
            if diff<1e-9*max(loss,1.):break
        else:damping*=8.
    return loss,s,tries
def correct(wave,fixture):
    prof,_,_=prepare(wave,fixture,DEFAULT)
    fitted=local_fit(prof,fixture,wave[-1],SIGMA)
    answers={};timing={}
    for m in ['both','project']:
        start=tick();out=[];loss=[];tries=[]
        for k,(loc,u,W,*_) in enumerate(fitted):
            # Same starts available to both algorithms. Continue from preceding bin only.
            starts=[np.zeros_like(u),clip(cy(u))]
            if out:starts.append(out[-1])
            options=[step(loc,W,s,m) for s in starts]
            l,s,_=min(options,key=lambda o:o[0])
            out.append(s);loss.append(l);tries.append(sum(x[2] for x in options))
        answers[m]=np.array(out);answers[m+'_loss']=np.array(loss);answers[m+'_tries']=np.array(tries)
        timing[m]=tick()-start
    return answers,timing
def resonator(f,x):
    # Passive reflection, one low-pass all-pass and a rational matched delay chain.
    a,b,d,f0,q,t=x
    s=1j*f;g=f0/q
    return a*(b-s)/(b+s)*((1-s*t/128)/(1+s*t/128))**64*(s*s+(1-d)*g*s+f0*f0)/(s*s+g*s+f0*f0)
def fit_pole(f,obs):
    def fun(x):
        z=resonator(f,x)-obs
        return np.r_[z.real,z.imag]
    mid=f[np.argmin(abs(obs))];best=None
    for t in np.linspace(0,6,8):
        for a in [-.96,.96]:
            ans=least_squares(fun,[a,mid,.45,mid,500,t],bounds=([-.999999,.01,0,f[0],10,0],[.999999,200,2,f[-1],1e5,10]),x_scale='jac',max_nfev=350)
            if best is None or ans.cost<best.cost:best=ans
    return best
def run():
    rows=[];results={}
    for key in [*MEASURED,'EM-line','EM-bent']:
        z=np.load(O/'external'/(key+'.npz'))
        f,idx=z['f']*1e-9,z['ids']; test=np.ones(len(f),bool);test[idx]=False
        t=tick();ans,cost=correct(z['wave'],characterize(fullbank(z['f'][idx],2,False)))
        extra=tick()-t-cost['both']-cost['project']
        if key=='NPL':
            t=tick();opt=fit_pole(f[idx],ans['both'][:,0,0]);cost['resonator']=tick()-t
            ans['resonator']=opt.x;dump(O/'external/npl_fit.json',dict(x=opt.x,cost=opt.cost,nfev=opt.nfev,stop=opt.status))
        save(O/'chord'/(key+'.npz'),**ans)
        ref=z['reciprocal'];y=cy(ref)
        for m in cost:
            if m=='resonator':
                s=np.zeros_like(ref);s[:,0,0]=resonator(f,opt.x)
            else:s=interp1d(f[idx],ans[m],axis=0)(f)
            e=norm(s-ref);rr=100*rel(cy(s),y)
            rows.append(dict(key=key,method=m,train=e[idx].max(),hold=e[test].max(),mean=e[test].mean(),
                 hold_med=np.median(e[test]),RMS=np.sqrt(np.mean(e[test]**2)),raw_hold=norm(s-z['raw'])[test].max(),
                 Y_hold=rr[test].max(),Ytrain=rr[idx].max(),front_cpu=extra[1],extra_cpu=cost[m][1],wall=cost[m][0],
                 evals=ans[m+'_tries'].sum() if m!='resonator' else opt.nfev))
            print(key,m,e[test].max(),rr[test].max(),flush=True)
    wcsv('chord.csv',rows)
if __name__=='__main__':run()
