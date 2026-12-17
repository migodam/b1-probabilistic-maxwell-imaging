"""Class-assisted fitting. Read only the training packet and accepted Joint material."""
import os,sys,csv,time,json,argparse
from pathlib import Path
home=Path(__file__).resolve().parent
scratch=home.parents[1]/'.artifacts'/home.name/'family'
scratch.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(home.parent/'paper_a_vpd_tone_convergence_20261217'))
os.environ.update(TONE_BASE='t4',CUDA_VISIBLE_DEVICES='')
from wavelet import PEC,field,rt,t,pack,jac,training,powers,fld,read,load,W,np,norm
from scipy.optimize import least_squares,lsq_linear
t.set_num_threads(1)
edges=np.linspace(-15.,15.,21);d=edges[1]-edges[0]
nodes,weights=np.polynomial.legendre.leggauss(12)
names='cx cy cz outer halfheight eye_y halfsep ball chi core_fraction core_fill'.split()
lo=np.array([-6.,-10.,-6., 3.,.5,0.,1.,.5,.1,.08,0.])
hi=np.array([ 6.,  3., 6.,14.,7.,13.,11.,6.,12.,.92,1.])
seed=np.array([0.,-5.,0.,7.5,3.,7.5,4.,3.,6.,.5,1.])
def disk(x,y,r):
    # Signed integral from (0,0) to each grid vertex, then rectangular differences.
    r=np.atleast_1d(r)[None,None,:]
    u=(edges[:,None,None]-x)/np.maximum(r,1e-15)
    v=(edges[None,:,None]-y)/np.maximum(r,1e-15)
    a,b=np.minimum(abs(u),1.),np.minimum(abs(v),1.)
    c=np.minimum(a,np.sqrt(np.maximum(0.,1.-b*b)))
    def I(q):return .5*(np.arcsin(q)+q*np.sqrt(np.maximum(0.,1-q*q)))
    F=(c*b+I(a)-I(c))*np.sign(u)*np.sign(v)*r**2
    return np.clip(np.diff(np.diff(F,axis=0),axis=1)/d**2,0.,1.)
def ball(x,y,z,r):
    l=np.maximum(edges[:-1]-z,-r);u=np.minimum(edges[1:]-z,r);h=np.maximum(0,u-l)/2
    zz=(l+u)[:,None]/2+h[:,None]*nodes
    A=disk(x,y,np.sqrt(np.maximum(0.,r*r-zz.ravel()**2))).reshape(20,20,20,-1)
    return (A@weights)*(h/d)
def shape(p):
    x,y,z,r,h,s,b,R,k,q,g=p
    height=np.maximum(0.,np.minimum(edges[1:],z+h)-np.maximum(edges[:-1],z-h))/d
    cyl=(disk(x,y,r)-(1-g)*disk(x,y,r*q))*height
    return (k*np.clip(cyl+ball(x-b,s,z,R)+ball(x+b,s,z,R),0,1)).ravel()
def derivative(p,m):
    M=[]
    for j in range(m):
        u=p.copy();v=p.copy()
        u[j]=min(hi[j],p[j]+.0001);v[j]=max(lo[j],p[j]-.0001)
        M.append((shape(u)-shape(v))/(u[j]-v[j]))
    return np.array(M).T
def init(x):
    def full(y):return np.r_[y,.5,1.]
    res=least_squares(lambda p:shape(full(p))-x,seed[:9],jac=lambda p:derivative(full(p),9),
        bounds=(lo[:9],hi[:9]),max_nfev=80,ftol=1e-8)
    return full(res.x),res.nfev
def high_init(x,free):
    K=float(np.clip(np.quantile(x,.999),.11,11.99))
    ix=np.array(list(range(8))+([9,10] if free else []))
    def full(y):
        p=seed.copy();p[8]=K;p[ix]=y;return p
    res=least_squares(lambda p:shape(full(p))-x,seed[ix],jac=lambda p:derivative(full(p),11)[:,ix],
        bounds=(lo[ix],hi[ix]),max_nfev=80,ftol=1e-8)
    return full(res.x),res.nfev
def one(a,mode):
    wall=time.perf_counter();cpu=time.process_time()
    k=next(r for r in read('long_choices') if r['which']=='last' and int(r['a'])==a and r['method']=='Joint')
    src=load(W/'sealed'/(k['point']+'.npz'));O,f=training(a)
    den,_,nu,E,_=powers(O,src['blank']);w=1/np.sqrt(6*E)
    p,init_n=high_init(src['x'],mode=='highfree') if mode.startswith('high') else init(src['x'])
    print('Seed',a,mode,init_n,p,flush=True)
    m=11 if mode.endswith('free') else 9
    started=time.perf_counter()
    units=[PEC(20,300.,np.array([v])) for v in f]
    setup=time.perf_counter()-started
    tag=f'{a}_{mode}';log=home/'data'/('family_trace_'+tag+'.csv')
    def forward(par,previous):
        x=shape(par);T=[];jacs=[];err=0.;states=[]
        with t.no_grad():
            for i,(sy,alpha) in enumerate(zip(units,fld.loss(f))):
                start=previous[i] if previous else None
                st=field(sy,rt(x),start=start,limit=12)
                T.append(st.all_T[0].cpu().numpy());err=max(err,st.err);states.append(st.W)
                jacs.append(jac(st.W[0].cpu().numpy(),alpha)*w[i])
        T=np.stack(T);A=np.concatenate(jacs,0)
        y=(pack(T[:,:16]-O)*w[:,None]).ravel()
        return dict(x=x,T=T,cost=float(y@y),states=states,A=A,y=y,err=float(err),raw=norm(T[:,:16]-O)/den)
    mu=.01;history=[];base=None;count=0;stop='limit';nsmall=0;step=0.
    while count<=18:
        start=time.perf_counter()
        out=forward(p,None if base is None else base['states'])
        obj=out['cost'];accept=base is None or obj<base['cost']
        rho=0. if count==0 else (base['cost']-obj)/max(1.e-22,pred)
        history.append(dict(a=a,model=mode,trial=count,accepted=int(accept),mu=mu,ratio=rho,phi=obj,
              raw=out['raw'],err=out['err'],sec=time.perf_counter()-start,wall=time.perf_counter()-wall,
              cpu=time.process_time()-cpu,setup=setup,**dict(zip(names,p))))
        with log.open('w',newline='') as g:
            writer=csv.DictWriter(g,history[0].keys());writer.writeheader();writer.writerows(history)
        print(tag,count,accept,'phi=%.7g'%obj,'raw=%.5g'%out['raw'],'s=%.2f'%(time.perf_counter()-start),p.round(4),flush=True)
        if accept:
            if base is not None:
                nsmall=nsmall+1 if (base['cost']-obj)/max(base['cost'],1.e-22)<1.e-4 else 0
                mu=np.clip(mu*(.35 if rho>.7 else 3 if rho<.2 else 1),1e-7,1e6)
            base=out;q=p.copy();ix=count
            if nsmall>=3:stop='three small reductions';break
        else:
            mu*=8.;nsmall=0
        del out
        if count==18:break
        J=base['A']@derivative(q,m);y=base['y']
        scale=np.maximum(norm(J,axis=0),norm(J)*.02)
        sol=lsq_linear(np.vstack([J,np.sqrt(mu)*np.diag(scale)]),np.r_[-y,np.zeros(m)],
                     bounds=(lo[:m]-q[:m],hi[:m]-q[:m]),method='bvls',tol=1.e-11)
        assert sol.success
        dp=sol.x
        pred=float(y@y-norm(y+J@dp)**2)
        if pred<max(1.e-16,1.e-10*base['cost']):stop='no predicted gain';break
        p=q.copy();p[:m]+=dp;p=np.clip(p,lo,hi)
        count+=1
    stats=dict(a=a,model=mode,source=k['point'],ix=ix,stop=stop,tries=count,accept=sum(r['accepted'] for r in history)-1,
        phi=base['cost'],raw=float(base['raw']),wall=time.perf_counter()-wall,cpu=time.process_time()-cpu,
        err=base['err'],setup=setup,init_n=init_n,**dict(zip(names,q)))
    np.savez(scratch/(tag+'.npz'),x=base['x'],T=base['T'],blank=src['blank'],p=q,meta=json.dumps(stats))
    print('fixed',tag,stats,flush=True)
    del units
    sy=PEC(20,300.,np.array([fld.fc*1.318]))
    with t.no_grad():s=field(sy,rt(base['x']),limit=12)
    np.savez(scratch/(tag+'_forecast.npz'),x=base['x'],T=s.all_T[0].cpu().numpy(),blank=sy.D[0,:,:16].cpu().numpy(),
            err=s.err,wall=time.perf_counter()-wall-stats['wall'],cpu=time.process_time()-cpu-stats['cpu'])
if __name__=='__main__':
    one(int(sys.argv[1]),sys.argv[2])
