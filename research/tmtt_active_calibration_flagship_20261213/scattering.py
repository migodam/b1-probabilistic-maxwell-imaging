"""Exposed alternative on the reciprocal disk, before and after global contraction."""
from sources import *
from score import unwrap
from scipy.linalg import lstsq
def delay(f,t):
    return ((1-1j*f*t/256)/(1+1j*f*t/256))**128
def upper(p,c):
    """Bound each frequency half interval by evaluating at its center with a scalar resolvent remainder."""
    P,R=unwrap(p,c);R=vf.matrices(R,2)
    A=vf.matrices(c[:1],2)[0];rho=np.linalg.svd(R,compute_uv=False)[:,0]
    scale=max(8,2*max(abs(P)))
    near=np.array([0.,scale,*P.imag[P.imag>0]])
    near=np.unique(near);peak=0.;bound=0.;splits=0
    for far in [False,True]:
        a,b=(np.array([0.]),np.array([1./scale])) if far else (near[:-1],near[1:])
        for it in range(38):
            if len(a)==0:break
            mid=(a+b)*.5;h=(b-a)*.5
            z=1j-mid[:,None]*P if far else 1j*mid[:,None]-P
            k=mid[:,None]/z if far else 1/z
            v=np.linalg.svd(A+(k@R.reshape(len(P),4)).reshape(-1,2,2),compute_uv=False)[:,0]
            peak=max(peak,v.max())
            if far:
                mind=1-abs(P)*b[:,None]
            else:
                mind=abs(1j*np.clip(P.imag,a[:,None],b[:,None])-P)
            # Include the linear term as a matrix to retain cancellations.
            deriv=(1j if far else -1j)/z**2
            d=np.linalg.svd((deriv@R.reshape(len(P),4)).reshape(-1,2,2),compute_uv=False)[:,0]
            rem=((abs(P) if far else 1.)/(abs(z)**2*mind))@rho
            u=v+h*d+h**2*rem
            keep=u>max(.99999,peak+1.e-5)
            if it==37 or len(a)>50000:keep[:]=False
            bound=max(bound,max(u[~keep],default=0.))
            splits+=int(keep.sum())
            a,b=np.r_[a[keep],mid[keep]],np.r_[mid[keep],b[keep]]
    return float(bound),float(peak),splits
def fit(f,y,m,move):
    t=max(0.,-np.polyfit(f,np.unwrap(np.angle(y[:,0,1])),1)[0]) if move else 0.
    s=1j*f
    target=(y/delay(f,t)[:,None,None])[:,*np.triu_indices(2)]
    p,_,_=vf.relocate(s,target,m)
    a=vf.basis(s,p);x=a[:,[0,*range(3,a.shape[1])]]
    design=np.vstack([x.real,x.imag]);scale=np.linalg.norm(design,axis=0)
    r=lstsq(design/scale,np.vstack([target.real,target.imag]),cond=1.e-11,lapack_driver="gelsy")[0]/scale[:,None]
    c=np.insert(r,[1,1],0,axis=0)
    b,peak,steps=upper(p,c)
    return dict(c=c,poles=p,t=t,g=min(1.,(1-1e-6)/b),b=b,peak=peak,steps=steps)
def readout(u,f,repair=True):
    return (u['g'] if repair else 1.)*vf.matrices(vf.basis(1j*f,u['poles'])@u['c'],2)*delay(f,u['t'])[:,None,None]
def solve(f,obs):
    rows=[]
    for m in [2,4,6,8,10,12,16,20,24,32]:
        for move in [False,True]:
            losses=[]
            for parity in (0,1):
                a=np.arange(len(f))%2==parity
                model=fit(f[a],obs[a],m,move)
                losses.append(float(np.linalg.norm(readout(model,f[~a])-obs[~a])**2))
            rows.append(dict(m=m,move=move,score=sum(losses)))
    choice=min(rows,key=lambda x:x['score'])
    model=fit(f,obs,choice['m'],choice['move'])
    return model,choice,rows
def run():
    rows=[]
    for key in [*MEASURED,'EM-line','EM-bent']:
        z=np.load(O/'external'/(key+'.npz'));f=z['f']*1e-9;idx=z['ids']
        y=np.load(O/'chord'/(key+'.npz'))['both']
        t=tick();model,choice,tests=solve(f[idx],y);tm=tick()-t
        pred=readout(model,f);raw=readout(model,f,False);g=np.linspace(f[0],f[-1],14001)
        dst=O/'scattering'/(key+'.npz')
        save(dst,**model,pred=pred,raw=raw,dense_f=g,dense=readout(model,g))
        dump(dst.with_suffix('.json'),tests)
        test=np.ones(len(f),bool);test[idx]=False
        ref=z['reciprocal']
        rows.append(dict(key=key,**choice,**{k:model[k] for k in ['t','g','b','peak','steps']},
              hold=norm(pred-ref)[test].max(),S_raw=norm(pred-z['raw'])[test].max(),S_pre=norm(raw-ref)[test].max(),
              Y_hold=100*rel(cy(pred),cy(ref))[test].max(),Y_med=100*np.median(rel(cy(pred),cy(ref))[test]),cpu=tm[1],wall=tm[0]))
        print(rows[-1],flush=True)
    wcsv('scattering.csv',rows)
if __name__=='__main__':run()
