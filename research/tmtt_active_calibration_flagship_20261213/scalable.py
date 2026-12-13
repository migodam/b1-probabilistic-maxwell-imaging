"""Large direct-arm matrix recovery and an optional orthogonal-mode device prior."""
from engine import *
from scipy.fft import dct
from scipy.special import softmax
def shift(y,r):
    eye=np.eye(len(y))
    return np.linalg.solve(eye+r*y,y)-y
def resolve(*,wave,loads,series_arms,f_ghz,policy=DEFAULT,basis=None):
    r,s=series_arms; n=wave.shape[-1];m=len(wave)-3
    if m not in (5,6) or r<=0:raise ValueError('five or six anchors then A, B and C')
    if basis is not None and (not np.isrealobj(basis) or not np.allclose(basis.T@basis,np.eye(n))):raise ValueError('real orthogonal modal fixture required')
    M=[];Y=[];alt=[];check=[];times=[];strict=[]
    for j,ww in enumerate(wave.transpose(1,0,2,3)):
        start=tick()
        fit=calibrate('shared',loads=loads,waves=ww[:m],target=ww[-2],reciprocal=True)
        p=fit['M'];h=-fit['delta_y'];k=-sym(decode(p,ww[-1])-decode(p,ww[0]))
        u=h/2+sqrtm(h@h/4+h/r)
        lin=np.linalg.lstsq(k-h,h/r-k/s[j],rcond=1.e-10)[0]
        extra=sp.lft(p,shift(u,s[j]))
        check.append(rel(extra,ww[-1]));strict.append(fit['diagnostics'].get('strict',-1))
        M.append(p);Y.append(u);alt.append(sym(lin));times.append(tick()-start)
    raw=np.array(Y)
    ans=dict(local=raw,linear=np.stack(alt),witness=np.array(check),strict=np.array(strict),mats=np.stack(M),times=times)
    if basis is not None:
        # White modal readout approximation, explicitly different from the full small-board GLS.
        f=1j*np.array(f_ghz);modes=np.diagonal(basis.T@raw@basis,axis1=1,axis2=2)
        t=tick();est=[];orders=[];errors=[];bank=[]
        for j,y in enumerate(modes.T):
            sigma=8*policy.sigma
            R=np.broadcast_to(np.eye(2)/sigma,(len(f),2,2))
            pool=[];failed=0
            for order in range(7):
                try:
                    p,*_=vf.relocate(f,y[:,None],order)
                    p,c,G,info=vf.refine(f,y[:,None],R,p)
                    z,stats=vf.repair(p,c,1,G)
                    if not stats['certified'] or any(x['reject'] for x in criterion(p,z,1,np.median(abs(y)))):continue
                    pred=(vf.basis(f,p)@z)[:,0]
                    score=np.linalg.norm(pred-y)**2/sigma**2+policy.penalty*(2*order+3)*np.log(2*len(f))
                    pool.append((score,pred,order,p,z))
                except (ValueError,np.linalg.LinAlgError,ArithmeticError):failed+=1
            w=softmax(-.5*np.array([i[0] for i in pool]))
            est.append(w@np.stack([r[1] for r in pool]))
            orders.append(pool[w.argmax()][2]);errors.append(failed)
            for a,(_,_,order,p,z) in zip(w,pool):
                if a!=0:bank.append((j,a,order,p,z))
        ans.update(vf=basis@ (np.stack(est,axis=1)[:,:,None]*basis.T),orders=orders,failures=errors,vf_cost=tick()-t)
        for j,(idx,a,order,p,c) in enumerate(bank):
            ans['mode'+str(j)]=np.array([idx,a,order])
            ans['pole'+str(j)]=p;ans['coef'+str(j)]=c
    return ans
def load_basis(n):
    return dct(np.eye(n),norm='ortho')
def run():
    from classical import shunts,make_nonrec
    from touchstone_io import cascade_s
    rows=[]
    for n in [16,64]:
        rng=np.random.default_rng(71374+n);V0=load_basis(n)
        loads=shunts(n);k=round(np.sqrt(n))
        tags=np.linspace(.17,1.56,k)
        loads=np.concatenate([loads[:3],[np.diag(tags[np.arange(n)//k]),np.diag(tags[np.arange(n)%k])],loads[-1:]])
        # Uniform matched coupler through an orthogonal combiner with phase delay.
        I=np.eye(n);O0=0*I;H=np.block([[O0,.9*V0.T],[.9*V0,O0]])
        freq=F_GHZ;series=.498;s=.066+1/(2j*np.pi*F*50*.5e-12)
        a=rng.uniform(.35,1.3,n);b=rng.uniform(.8,2.65,n);c=rng.uniform(.2,.8,n)
        obs=[];ref=[];test=[]
        for j,f in enumerate(freq):
            y=a+c/(1+1j*b*(f/2.45-2.45/f))
            u=(V0*y)@V0.T
            parasitic=(.08+.024j*f)*I+.04*loads[-1]
            front=H*np.exp(-2j*np.pi*.056*f)
            ys=np.concatenate([loads+u,[u,u+shift(u,series),u+shift(u,s[j])]])+parasitic
            clean=cascade_s(front,cy(ys))
            obs.append(sym(clean+SIGMA/np.sqrt(2)*(rng.normal(size=clean.shape)+1j*rng.normal(size=clean.shape))))
            ref.append(u)
            if j in (0,70,140):
                l=shunts(n);non=make_nonrec(front[None])[0]
                z=cascade_s(non,cy(l+I));ww=cascade_s(non,cy(u))
                est=calibrate(loads=l,waves=z,target=ww)
                test.append(norm(est['delta_y']-(u-I))/norm(u-I))
        wave=np.stack(obs,axis=1);truth=np.stack(ref)
        save(O/'large'/f'wave{n}.npz',wave=wave,basis=V0,loads=loads,f=freq,series=series,s=s)
        res=calibrate(wave=wave,loads=loads,series_arms=(series,s),f_ghz=freq,basis=V0)
        save(O/'large'/f'fit{n}.npz',**res);save(O/'large'/f'truth{n}.npz',truth=truth)
        r=dict(n=n,nonrec_clean_max=max(test),c_med=np.median(res['witness'])*100,c_max=max(res['witness'])*100,
           cpu=np.sum(np.array(res['times'])[:,1]),wall=np.sum(np.array(res['times'])[:,0]),vf_cpu=res['vf_cost'][1],vf_wall=res['vf_cost'][0],
           strict=np.sum(res['strict']),fail=sum(res['failures']))
        for m in ['local','linear','vf']:
            e=rel(res[m],truth)*100
            r[m+'_med']=np.median(e);r[m+'_max']=max(e)
        print(r,flush=True);rows.append(r);wcsv('large.csv',rows)
if __name__=='__main__':run()
