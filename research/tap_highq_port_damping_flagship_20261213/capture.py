"""Sealed synthetic measurements. GPU solves open current equation before matching."""
from collect import *
from fast import ct,rt,t,DEVICE,sq,sync
from optimizer import DEFAULT
FREQ=fc*np.array(DEFAULT)
def currents(raw,box,a):
    w=ct(np.repeat(box,3,axis=1)*a)[...,None];n=w.size(1)
    B=ct(raw[:n,n:]);W=raw[n:,n:]+np.eye(18)/3
    mask=t.eye(n,dtype=t.float64,device=DEVICE)-w*ct(raw[:n,:n])
    b=w*B[:,:M]
    # independent pivoted full complex128 LU, not the recursive inverse solver
    J=t.linalg.solve_ex(mask,b,check_errors=True).result
    res=(sq(b-mask@J).sum(-2)/sq(b).sum(-2)).amax(-1).sqrt().cpu().numpy()
    assert np.max(res)<1e-9
    T=W[:,:M]+(B.T@J).cpu().numpy()
    return T@np.linalg.inv(np.eye(M)-1j*H0*T[:,:M]),res,W[:,:M]@np.linalg.inv(np.eye(M)-1j*H0*W[:M,:M])
def encode(path,idx,q,n,peaks,samples=5,f=FREQ):
    start=time()
    deps=[path/('i%d_q%d_e%d.npz'%(idx,q,p)) for p in peaks]
    if all(p.exists() for p in deps):return
    x=np.stack([make(idx,n,p,samples) for p in peaks])
    v=x.reshape(len(peaks),-1)
    pos=v[0]>0
    reads=[];blank=[];logs=[]
    for j,(a,g) in enumerate(zip(loss(f),cavity(n,q,ROI,f,mask=pos,level=1))):
        t0=time()
        T,e,U=currents(g,v[:,pos],a)
        reads.append(T);blank.append(U)
        logs.append([[f[j],len(g),time()-t0,err,norm(u[:M]-u[:M].T)/norm(u[:M]),np.linalg.svd(cal(u),compute_uv=False)[0]] for u,err in zip(T,e)])
        assert all(r[-2]<1e-8 and r[-1]<1+1e-9 for r in logs[-1])
        del g
    for path,p,z,r,log in zip(deps,peaks,x,np.swapaxes(reads,0,1),np.swapaxes(logs,0,1)):
        path.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path,x=z,idx=idx,peak=p,samples=samples,side=ROI,n=n,level=1,q=q,f=f,
                            T=r,T0=blank,log=log,wall=(time()-start)/len(peaks))
    print('sealed',idx,q,len(peaks),'fine',n,'wall',round(time()-start,3),'peak residual',np.max(np.array(logs)[:,:,3]),flush=True)
def cohort(label):
    if label=='primary':return [(i,QMAIN,16,[metadata(i)['peak']]) for i in range(1,13)]
    if label=='phase':return [(i,q,12,[4,6,9,12]) for q in (30,100,300,1000) for i in (0,-11,-12,-13)]
    if label=='repeat':return [(i,QMAIN,12,[metadata(i)['peak']]) for i in range(1,13)]
    if label=='devcheck':return [(j,QMAIN,12,[4,6,9,12]) for j in [-1,-2,-3,-4]]
    raise KeyError(label)
if __name__=='__main__':
    label=sys.argv[1]
    print(DEVICE,t.cuda.get_device_name() if DEVICE=='cuda' else '')
    for i,q,n,peaks in cohort(label):encode(ROOT/label,i,q,n,peaks)
    bundle(label)

