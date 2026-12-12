"""Small synthetic linear-algebra checks. No measurement or archived estimate is opened."""
from pathlib import Path
import argparse
from types import SimpleNamespace
import json
import numpy as np
from scipy.ndimage import convolve1d
from coherent import gram,evaluate,relative


def K(h):
    for j in range(3):h=convolve1d(h,[1/8,3/4,1/8],axis=j,mode="constant",cval=0.)
    return h


def test():
    rng=np.random.default_rng(8130507)
    def rand(shape):
        return rng.standard_normal(shape)+1j*rng.standard_normal(shape)
    z=np.zeros((4,4,4))
    working=np.sort(rng.choice(z.size,16,replace=False))
    ids=np.sort(working[:13])
    z.ravel()[ids]=rng.uniform(.2,2.,size=len(ids))
    n=len(working)
    x=rng.uniform(.1,.7,size=n)
    dx=rng.standard_normal(n)
    dx[len(ids):]=0.
    norm=12.
    worlds=[]
    jac=[]
    fields={}
    for f in (4100,4200):
        inst=SimpleNamespace(gain_pp=.7-.12j,fit_weight=1.4,conjugate_model=f==4200)
        G=rand((3*n,3*n))*.003
        G=G+G.T
        I=np.eye(3*n)
        T=rand((3*n,6))
        R=rand((3*n,5))
        r,s=np.nonzero(rng.random((5,6))>.2)
        p=SimpleNamespace(_source_rows=s,_receive_rows=r,keys=np.zeros((len(s),5)),rx_scale=1.9j)
        def jv(T,R,d,p=p):
            rect=R.reshape(5,-1)@(T*d).reshape(6,-1).T
            return p.rx_scale*rect[p._receive_rows,p._source_rows]
        def jh(T,R,q,p=p):
            b=np.zeros((5,6),dtype=complex)
            b[p._receive_rows,p._source_rows]=np.conj(p.rx_scale)*q
            return np.einsum("rt,rcn,tcn->n",b,R.conj(),T.conj())
        def pull(q,t,i=inst):
            c=i.gain_pp*i.fit_weight/t
            return c*np.conj(q) if i.conjugate_model else np.conj(c)*q
        p.jv,p.jh=jv,jh
        engine=SimpleNamespace(port=p,inst=inst,pull=pull)
        def response(y,T=T,R=R,G=G,p=p,i=inst):
            X=np.diag(np.repeat(y,3))
            total=np.linalg.solve(I-G@X,T)
            v=p.rx_scale*(R.T@X@total)[p._receive_rows,p._source_rows]
            return (v.conj() if i.conjugate_model else v)*i.gain_pp*i.fit_weight/norm
        worlds.append(response)
        def pack(a):
            return np.linalg.solve(I-G@np.diag(np.repeat(x,3)),a).T.reshape(a.shape[1],n,3).transpose(0,2,1)
        tx,rx=pack(T),pack(R)
        fields[f]=engine,tx,rx
        V=np.array([jv(tx,rx,d) for d in np.eye(n)]).T
        jac.append((V.conj() if inst.conjugate_model else V)*inst.gain_pp*inst.fit_weight/norm)
    active,H,m=gram(z,working,fields,norm)
    assert np.array_equal(active,ids)
    J=np.vstack(jac)[:,:len(active)]
    ref=(J.conj().T@J).real
    fd=1.e-5
    direct=np.concatenate([(fun(x+fd*dx)-fun(x-fd*dx))/(2*fd) for fun in worlds])
    gram_error=relative(H,ref/np.trace(ref))
    wave_error=relative(J@dx[:len(active)],direct)
    u=z/2.
    w=(1+2*u)/(1+2*u).sum()
    h=rng.normal(size=u.shape)
    dh=rng.normal(size=u.shape)
    def loss(h):
        e=K(h)-u
        q=J@e.ravel()[ids]
        return float(np.sum(w*e**2)+np.vdot(q,q).real/np.trace(ref))
    e=K(h)-u
    f,b=evaluate(e,w,active,H)
    hgrad=w*e
    hgrad.ravel()[ids]+=b
    g=2*K(hgrad)
    approx=(loss(h+fd*dh)-loss(h-fd*dh))/(2*fd)
    loss_error=abs(loss(h)-f["total"])
    gradient_error=abs(approx-np.vdot(g,dh))
    assert max(gram_error,loss_error)<1.e-12
    assert max(wave_error,gradient_error)<1.e-8
    return dict(seed=8130507,synthetic_sites=n,active=len(ids),complex_rows=len(J),
          wave_direction_error=float(wave_error),gram_error=gram_error,trace=float(np.trace(H)),
          jacobian_probe=m["jv_error"],normal_product=m["normal_error"],
          loss_abs_error=float(loss_error),gradient_abs_error=float(gradient_error),
          off_diagonal_frobenius_fraction=float(np.linalg.norm(H-np.diag(np.diag(H)))/np.linalg.norm(H)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).parent/"transfer_check.json")
    args=p.parse_args()
    results=test()
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(results)
