"""Offline tangent comparison at fixed, archived points. No truth or acquired verification data."""
from a_paths import *
import time,resource
from numpy.linalg import norm,solve,inv
from functools import lru_cache
sys.path.insert(0,str(W/'input/source'))
import field as fld
def load(z,h=12):
    L=inv(np.eye(16)-1j*h*z);return L@z,L
def tv(x):
    idx=np.arange(512).reshape((8,)*3)
    u,v=np.concatenate([np.stack((np.take(idx,np.arange(7),d).ravel(),np.take(idx,np.arange(1,8),d).ravel()),1) for d in range(3)]).T
    d=x[u]-x[v];r=np.sqrt(d*d+.06**2);c=.0016/len(d)
    Q=np.zeros((512,512));Q[u,v]=Q[v,u]=-c/r;Q.flat[::513]=-Q.sum(1)
    return c*(r-.06).sum(),Q@x,Q
def active(H,g,x,reg):
    a=H+reg*np.eye(512);free=-solve(a,g)
    hit=((x+free<0)&(g>0))|((x+free>12)&(g<0))
    u=np.where(hit,np.clip(x+free,0.,12.)-x,0.)
    aa=np.where(hit[None,:]|hit[:,None],0.,a)+np.diag(hit.astype(float))
    p=u-solve(aa,np.where(hit,0.,g+a@u));clip=np.clip(p+x,0.,12.)-x
    w=np.clip(x-g/a.diagonal(),0.,12.)-x
    def step(s):
        n=-g@s;d=s@(a@s);length=np.clip(n/max(d,1e-28),0.,1.)
        return length*(n-.5*length*d),length,s*length
    q,t,z=step(clip);j,t1,z1=step(w)
    return free,clip,z if q>=j else z1,t if q>=j else t1,'active' if q>=j else 'diagonal',hit.mean()
def band(b):
    t0=time.perf_counter();cpu=time.process_time();rows=[];cnt=0
    dst=W/'same';dst.mkdir(exist_ok=True,parents=True)
    def train(r):return np.load(W/'input/data/train'/(key(b,r)+'.npz'))
    f=train(0)['f'];alpha=fld.loss(f)
    cores=fld.build(8,300,f=f);blank=fld.empty(cores)[:,:16];setup=time.perf_counter()-t0
    def ev(x):
        nonlocal cnt
        cnt+=1;ts=[];ws=[];err=0.
        for c,a in zip(cores,alpha):
            t,w,fac,e=fld.solve(c,x,a)
            ts.append(t[:16]);ws.append(w);err=max(err,e)
        assert err<1e-7
        return np.array(ts),np.array(ws),err
    x0=np.full(512,.025)
    st=ev(x0)
    for i in range(6):
        r,l=divmod(i,3);S=train(r)['S'][l];O=(S-fld.ZERO*np.eye(16))/fld.GAIN
        U=(O+O.transpose(0,2,1))*.5;goal,Lu=load(U);scale=1/np.sqrt(6)/norm(goal-load(blank)[0],axis=(1,2))
        def phys(T):return (norm(T-O)/norm(O-blank))**2
        def obj(T,x,h):return np.sum((norm(load(T,h)[0]-load(U,h)[0],axis=(1,2))/norm(load(U,h)[0]-load(blank,h)[0],axis=(1,2)))**2)/6+tv(x)[0]
        for j,loc in enumerate(['start','Frozen','VPD']):
            if j==0:x=x0;T,w,err=st
            else:
                q=dict(np.load(A/'data/fit'/(name(b,r,loc)+'.npz')))
                tr=list(trail(q,l));ix=tr[10]['current']
                assert np.array_equal(q['states'][ix,l],q['states'][11,l])
                x=q['states'][ix,l];T,w,err=ev(x)
            rng=np.random.default_rng(np.random.SeedSequence(20261216,spawn_key=(BANDS.index(b),i,j)))
            u=rng.normal(size=len(x));u/=norm(u)
            dynamic,L=load(T);E=goal-dynamic;fixed=L@(U-T)@Lu
            v=w.reshape(6,512,3,16)
            J=np.einsum('fnki,fnkj->fnij',v,v)*alpha[:,None,None,None]
            left=L[:,None]@J;jd=left@L[:,None];jr=left@Lu[:,None]
            diff=jd-jr;rhs=-12j*left@E[:,None]
            vec=lambda z:np.einsum('fnij,n->fij',z,u)
            pack=dict(x=x,T=T,U=U,unsym=O,blank=blank,fields=w,alpha=alpha,direction=u,scale=scale)
            errors=[err]
            common=dict(object=f'Y{i+1:02d}',band=b,point=loc,delta=12,lambda_=0.3,
                residual_gap=norm(E-fixed)/norm(E),eq13_defect=norm(diff-rhs)/norm(diff),
                tangent_gap=norm(diff)/norm(jd),tangent_gap_dir=norm(vec(diff))/norm(vec(jd)),
                dynamic_before=obj(T,x,12),physical_before=phys(T),physical_tv_before=obj(T,x,0))
            for power in [4,5,6]:
                h=10.**(-power)*max(1.,norm(x));Tp,_,ep=ev(x+h*u);Tm,_,em=ev(x-h*u)
                pack[f'Tplus{power}']=Tp;pack[f'Tminus{power}']=Tm;errors.extend([ep,em])
                for k,vv,df in [('dynamic',jd,load(Tp)[0]-load(Tm)[0]),('refresh',jr,L@(Tp-Tm)@Lu)]:
                    common[f'{k}_fd{power}']=norm(df/(2*h)-vec(vv))/norm(vec(vv))
            y=(-E*scale[:,None,None]).ravel()
            _,gt,Q=tv(x)
            for mode,K in [('dynamic',jd),('refresh',jr)]:
                mat=(K*scale[:,None,None,None]).transpose(0,2,3,1).reshape(-1,512)
                Z=np.vstack([mat.real,mat.imag]); g=Z.T@np.r_[y.real,y.imag]+.5*gt;H=Z.T@Z+.5*Q
                reg=.3*max(1e-12,H.diagonal().mean())
                if mode=='dynamic':ref=reg
                for loading,la in [('native',reg),('shared',ref)]:
                    free,clip,step,sz,kind,hit=active(H,g,x,la)
                    cand=np.clip(x+step,0,12)
                    if mode=='dynamic' and loading=='shared':trial=pack['dynamic_native_T']
                    else:trial,_,e=ev(cand);errors.append(e)
                    tag=mode+'_'+loading+'_'
                    pack.update({tag+'T':trial,tag+'free':free,tag+'clip':clip,tag+'step':step,tag+'gradient':2*g})
                    rows.append(dict(**common,arm=mode,loading=loading,diagonal=la,model_scale=sz,
                        step_type=kind,active=hit,step_L2=norm(step),free_L2=norm(free),physical_after=phys(trial),
                        dynamic_after=obj(trial,cand,12),physical_tv_after=obj(trial,cand,0),residual_max=max(errors)))
            np.savez_compressed(dst/f'{b}_{i+1}_{loc}.npz',**pack)
            print(b,i+1,loc,'forward',cnt,'elapsed',round(time.perf_counter()-t0,2),flush=True)
    save(dst/f'{b}.csv',rows)
    save(dst/f'{b}_cost.csv',[dict(band=b,wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-cpu,setup_s=setup,forwards=cnt,tones=6,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))])
if __name__=='__main__':band(sys.argv[1])
