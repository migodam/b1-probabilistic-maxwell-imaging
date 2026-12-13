"""Two-dimensional parallel-plate Maxwell solve, H_z polarization, all discrete port modes."""
from common import *
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
def structure(kind,h):
    # millimetres. Uniform air near each reference plane.
    length=72 if kind=='filter' else 48
    x,y=np.meshgrid(np.arange(h/2,length,h),np.arange(-20+h/2,20,h),indexing='ij')
    if kind=='filter':
        inside=(abs(y)<4)|((x>=16)&(x<56)&(abs(y)<16))
        core=((x>=24)&(x<36)&(y>=-10)&(y<4))|((x>=42)&(x<48)&(abs(y-6)<4))
    elif kind=='feed':
        # both channels bend toward the middle, coupling aperture across the shared wall.
        bend=2*((x>=12)&(x<36)).astype(float)
        inside=(abs(abs(y)-(8-bend))<4)|((x>=20)&(x<26)&(abs(y)<4))
        core=(x>=14)&(x<20)&(y>=4)&(y<8)
    else:inside=abs(y)<4;core=np.zeros_like(inside)
    return inside,core
def solve(kind,h,freq,loss=.012):
    start=tick();active,core=structure(kind,h)
    idx=np.full(active.shape,-1);idx[active]=np.arange(active.sum())
    epsilon=np.where(core[active],(5.8 if kind=='filter' else 2.45)*(1-1j*loss),1.)
    edges=[]
    for a,b in [(idx[:-1],idx[1:]),(idx[:,:-1],idx[:,1:])]:
        ok=(a>=0)&(b>=0);edges.append(np.stack([a[ok],b[ok]]))
    a,b=np.hstack(edges);v=2/(epsilon[a]+epsilon[b])
    ports=[p for r in (idx[0],idx[-1]) for p in np.split(r[r>=0],2 if kind=='feed' else 1)]
    num=len(ports);width=len(ports[0]);N=active.sum()
    V=np.cos(np.pi/width*np.outer(np.arange(width)+.5,np.arange(width)))
    V/=np.linalg.norm(V,axis=0)
    i,j=np.block([a,b,a,b]),np.block([a,b,b,a])
    K=coo_matrix((np.r_[v,v,-v,-v],(i,j)),shape=(N,N)).tocsc()
    mu=4*np.sin(np.pi*np.arange(width)/(2*width))**2
    B=np.zeros((N,num))
    for r,p in enumerate(ports):B[p,r]=V[:,0]
    sign=np.repeat([1,-1],num//2);S=[];phase=[]
    ii=np.hstack([np.repeat(p,width) for p in ports]);jj=np.hstack([np.tile(p,width) for p in ports])
    for f in freq:
        k=2*np.pi*f*h*.001/299792458.
        u=1+.5*(mu-k*k)
        assert -1<u[0]<1 and u[1]>1
        z=u-np.sqrt((u*u-1).astype(complex))
        dt=(V*(1-z))@V.T
        cc=coo_matrix((np.tile(dt.ravel(),num),(ii,jj)),shape=(N,N)).tocsc()
        H=K+cc;H.setdiag(H.diagonal()-k*k)
        out=splu(H).solve(B*(1/z[0]-z[0]))
        S.append(-sign[:,None]*sign*(B.T@out-np.eye(num))*z[0])
        phase.append(z[0]**len(active))
    return np.stack(S),np.array(phase),tick()-start
def run():
    f=np.linspace(.5e9,4e9,281);rows=[];storage={'f':f}
    for kind in ['straight','feed','filter']:
        for h in [2.,1.,.5]:
            ff=f if h>=1 else f[::10]
            s,ref,cost=solve(kind,h,ff)
            check,_,_=solve(kind,h,ff[::7],0)
            row=dict(geometry=kind,h=h,bins=len(ff),reciprocity=norm(s-swap(s)).max(),
              lossless=norm(swap(check.conj())@check-np.eye(len(s[0]))).max(),
              sigma=np.linalg.svd(s,compute_uv=False).max(),wall=cost[0],cpu=cost[1])
            if kind=='straight':row.update(line=np.max(abs(s[:,0,1]-ref)),absolute=np.max(abs(s[:,0,1]-np.exp(-2j*np.pi*ff*.048/299792458))))
            if h<2:row.update(prev_max=rel(last[::10] if h<1 else last,s).max(),prev_median=np.median(rel(last[::10] if h<1 else last,s)))
            if kind=='feed':row.update(cross_db=20*np.log10(np.median(abs(s[:,0,3]))),minthrough=np.linalg.svd(s[:,:2,2:],compute_uv=False).min())
            storage[kind+str(h)]=s
            print(row,flush=True);last=s;rows.append(row)
    wcsv('mesh.csv',rows);save(O/'em/ports.npz',**storage)
if __name__=='__main__':run()
