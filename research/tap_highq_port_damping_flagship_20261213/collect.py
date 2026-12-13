"""High-resolution truth generation. Not imported by the inverse program."""
from field import *
from objects3 import make,metadata
from zipfile import ZipFile,ZIP_DEFLATED
import json
def bundle(label):
    with ZipFile(ROOT/(label+'.zip'),'w',ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted((ROOT/label).rglob('*')):
            if f.is_file() and f.suffix in ('.npz','.csv','.json'):z.write(f,f.relative_to(ROOT))
    print('bundled',label,flush=True)
def acquire(path,idx,peak=None,q=QMAIN,f=F,side=ROI,n=NT,samples=6,level=1):
    t=time();path=Path(path)
    if path.is_file():return
    path.parent.mkdir(parents=True,exist_ok=True)
    x=make(idx,n,peak=peak,samples=samples)
    pos=x.ravel()>0
    values=x.ravel()[pos]
    blank=[];read=[];log=[]
    for i,(a,raw) in enumerate(zip(loss(f),cavity(n,q,side,f,mask=pos,level=level))):
        t0=time()
        W=raw[-18:,-18:]+np.eye(18)/3
        D=np.linalg.inv(np.eye(M)-1j*H0*W[:M,:M])
        blank.append(W[:,:M]@D)
        u,e=direct(raw,values,a)
        read.append(u)
        log.append([f[i],len(raw),time()-t0,e,norm(u[:M]-u[:M].T)/norm(u[:M]),np.linalg.svd(cal(u),compute_uv=False)[0]])
        print(path.stem,len(values),i,'%.3fs'%(time()-t),'solve %.2fs'%log[-1][2],'%.2g'%e,flush=True)
        assert log[-1][-2]<1e-8 and log[-1][-1]<1+1e-9
    np.savez_compressed(path,x=x,q=q,f=f,side=side,idx=idx,samples=samples,level=level,peak=peak or metadata(idx)['peak'],
           T=read,T0=blank,log=np.array(log),wall=time()-t)
def dev():
    label='explore';folder=ROOT/label
    for idx in (-1,-2,-3,-4):
        acquire(folder/('d%d.npz'%(-idx)),idx,f=np.r_[F,fc*np.array([.60,.82,.925,.955,.997,1.10,1.185,1.366])])
        bundle(label)
if __name__=='__main__':dev()
