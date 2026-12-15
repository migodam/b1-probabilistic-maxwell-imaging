"""Independent PEC Yee-grid validation, without dyad.operators or field.match."""
from pathlib import Path
import sys,json
from time import perf_counter
import numpy as np
from numpy.linalg import norm,solve
from scipy.fft import dct,dst,idct
from scipy.linalg import lu_factor,lu_solve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from field import L,fc,ports,ROI,M,ZERO,GAIN,H0,save_csv,ROOT
A=ROOT/'vpd_evidence'
Q=1000;I=np.eye(16);eps=1+1j/Q
def axis_apply(a,axis,aligned,inverse):
    if aligned:return (idct if inverse else dct)(a,type=2,norm='ortho',axis=axis)
    z=np.moveaxis(a,axis,0).copy()
    z[0]=0
    z[1:]=dst(z[1:],type=1,norm='ortho',axis=0)
    return np.moveaxis(z,0,axis)
def change(a,d,inv):
    for i in range(3):a=axis_apply(a,i,i==d,inv)
    return a
def weight(a,d,center,width,h):
    # L2 projection of one 1-D pulse onto edge dual cells.
    cc=(np.arange(a)+(.5 if d else 0.))*h
    p=np.maximum(0,np.minimum(cc+.5*h,center+.5*width)-np.maximum(cc-.5*h,center-.5*width))/np.sqrt(h*width)
    if not d:p[0]=0
    return axis_apply(p,0,d,False)
def image_block(a,ix,jx,i,j,N):
    # Exact discrete cosine/sine addition identities. Cross-axes use half-offset sine sums.
    for d,n in enumerate(N):
        if (d==i)!=(d==j):
            z=np.roll(a,-1,axis=d)
            z.swapaxes(0,d)[-1]=0
            a=dst(z,type=3,axis=d)/(2*n)
        else:
            a=dct(a,type=1,n=n+1,axis=d)/(2*n)
    opts=[]
    for d,n in enumerate(N):
        x=ix[:,d,None];y=jx[None,:,d]
        def fold(v,mul):
            half=(i==d)!=(j==d)
            k=(v//2)%(2*n)
            return (np.minimum(k,2*n-k-int(half)),(np.where(k<n,mul,-mul) if half else mul))
        opts.append([fold(x-y,-1 if (i==d and j!=d) else 1),fold(x+y,-1 if d not in (i,j) else 1)])
    b=np.zeros((len(ix),len(jx)),complex)
    for x,s in opts[0]:
        for y,t in opts[1]:
            for z,u in opts[2]:b+=a[x,y,z]*s*t*u
    return b
def assemble(n,f):
    N=np.rint(n*L).astype(int);h=L/N
    p=np.ix_(*[2*np.sin(.5*np.pi*np.arange(v)/v)/h[d] for d,v in enumerate(N)])
    k2=(np.pi*f/1.49896229)**2;den=sum(y*y for y in p)-k2*eps
    def spectral(i,j):return ((k2 if i==j else 0)-p[i]*p[j]/eps)/den
    sphere=L/2+ROI*np.array([[-2,-1,0],[2,0,1]])/9
    radius=ROI*(57/(4*np.pi))**(1/3)/9
    idx=[];parts=[];sites=[]
    for i in range(3):
        grid=np.ix_(*[(np.arange(v)+.5*(i==d))*h[d] for d,v in enumerate(N)])
        hit=np.stack([sum((g-c)**2 for g,c in zip(grid,ctr))<radius**2 for ctr in sphere],-1)
        pos=np.where(hit.any(-1))
        idx.append(pos)
        parts.append(hit[pos].astype(float))
        sites.append(2*np.stack(pos,-1)+np.eye(3,dtype=int)[i])
    parts=np.vstack(parts)
    starts=np.cumsum([0]+[len(v) for v in sites]);sl=[slice(j,k) for j,k in zip(starts,starts[1:])]
    G=np.empty((len(parts),len(parts)),complex)
    for i in range(3):
        for j in range(i,3):
            g=image_block(spectral(i,j),sites[i],sites[j],i,j,N)
            G[sl[i],sl[j]]=g
            G[sl[j],sl[i]]=g.T
    # Independent product check of every polarization block via direct orthogonal transforms.
    v=np.random.default_rng(77501).normal(size=len(G))
    hv=np.zeros_like(v,dtype=complex)
    for j in range(3):
        src=np.zeros(N)
        src[idx[j]]=v[sl[j]]
        z=change(src,j,False)
        for i in range(3):
            hv[sl[i]]+=change(spectral(i,j)*z,i,True)[idx[i]]
    err=norm(G@v-hv)/norm(hv)
    assert err<1.e-10,err
    pos,w,pol=ports()
    B=np.zeros((len(G),M),complex)
    Z=np.eye(M,dtype=complex)/3
    modes=[]
    for ctr,width,j in zip(pos[:M],w[:M],pol[:M]):
        x,y,z=np.ix_(*[weight(a,d==j,ctr[d],width,h[d]) for d,a in enumerate(N)])
        modes.append(x*y*z)
    for l,(j,m) in enumerate(zip(pol[:M],modes)):
        for i in range(3):
            u=m*spectral(i,j)
            B[sl[i],l]=change(u,i,True)[idx[i]]
            for r in np.where(pol[:M]==i)[0]:
                Z[r,l]+=np.sum(modes[r]*u)
    return parts,G,B,Z,err,N

def close(z,h=H0):
    P=solve(I-1j*h*z,I)
    return P@z,P
def predict(x,parts,G,B,Z,alpha):
    chi=alpha*(parts@x)
    A=np.asfortranarray(-G*chi[None,:])
    A[np.diag_indices(len(A))]+=1
    W=lu_solve(lu_factor(A,overwrite_a=True,check_finite=False),B,check_finite=False)
    assert norm(W-B-G@(chi[:,None]*W))<1.e-9*norm(B)
    T,U=close(Z+B.T@(chi[:,None]*W))
    W=W@U
    jac=np.stack([W.T@((alpha*r[:,None])*W) for r in parts.T])
    return T,jac
def angles(truth,pred,jac):
    out={}
    for h in (0.,1.5,12.):
        a,P=close(pred,h)
        b,R=close(truth,h)
        for label,F in [('d',P),('f',R)]:
            g=np.real(((P@jac@F).conj()*(b-a)).sum((1,2)))
            c=np.array([5,11])-.025
            out[label+str(h)]=g@c/norm(g)/norm(c)
    return out
def main():
    dst=A/'yee';dst.mkdir(parents=True,exist_ok=True)
    with np.load(A/'balls'/'packets.npz') as rec:
        f=rec['f'];obs=(rec['clean']-ZERO*I)/GAIN;ref=(rec['blank']-ZERO*I)/GAIN
    rows=[]
    for n in (40,60,80):
        for j,v in enumerate(f):
            start=perf_counter()
            parts,G,B,Z,err,N=assemble(n,v)
            alpha=1+.004j*fc/v
            truth,_=predict(np.array([5.,11.]),parts,G,B,Z,alpha)
            initial,J=predict(np.full(2,.025),parts,G,B,Z,alpha)
            blank=close(Z)[0]
            np.savez_compressed(dst/('yee%d_%d.npz'%(n,j)),T=truth,T0=blank,Ti=initial,J=J,N=N,f=v)
            rows.append(dict(n=n,j=j,ratio=v/fc,N='x'.join(map(str,N)),edges=len(parts),product=err,
                blank=norm(blank-ref[j])/norm(ref[j]),scatter=norm((truth-blank)-(obs[j]-ref[j]))/norm(obs[j]-ref[j]),
                **angles(truth,initial,J),wall=perf_counter()-start))
            print(n,j,round(rows[-1]['wall'],3),flush=True)
            del G
    save_csv(dst/'comparison.csv',rows)
if __name__=='__main__':main()
