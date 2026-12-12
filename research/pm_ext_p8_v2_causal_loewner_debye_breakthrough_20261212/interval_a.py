"""A posteriori chord bounds for an entire band, without access to any unsampled waves."""
import argparse, time
import numpy as np
from score_a import F,read,store,sym,unwrap,direct,norm,truth,RUN,OUT,NAMES
from physical_modes import parts,descriptor
def mna_mid(name,target,f,h):
    n,circuit=parts(name,target)
    G,E=descriptor(n,circuit)
    # Frobenius bounds for J(f) and B(f)^-1 J(f). E is a block of a symmetric pencil.
    C=G[n:,:n]+1j*f[:,None,None]*E[n:,:n]
    B=G[n:,n:]+1j*f[:,None,None]*E[n:,n:]
    inv=np.linalg.inv(B)
    T=inv@C
    y=G[:n,:n]+1j*f[:,None,None]*E[:n,:n]-C.swapaxes(-2,-1)@T
    J=E[n:,:n]-E[n:,n:]@T
    rho=.5*h*norm(E[n:,n:]@inv)
    assert rho.max()<1.,(name,rho.max())
    bound=h**2/4*norm(J)*norm(inv@J)/(1-rho)**3
    return y,rho,bound
def chords(name,f,y,bg):
    h=np.diff(f)
    cent=f[:-1]+.5*h
    out=[]
    for target,truth_grid in [(True,y),(False,bg)]:
        check=[]
        for k in range(0,len(h),384):
            check.append(mna_mid(name,target,cent[k:k+384],h[k:k+384]))
        t,rho,d=[np.concatenate(a) for a in zip(*check)]
        residual=norm(t-.5*(truth_grid[1:]+truth_grid[:-1]))
        assert np.max(residual-d)<2e-11,(name,np.max(residual-d))
        out.append((d,rho.max(),residual.max()))
    # Minimum distance of the contrast chord to zero in the real Frobenius space.
    w=y-bg
    A=w[:-1].reshape(len(h),-1)
    B=(w[1:]-w[:-1]).reshape(len(h),-1)
    with np.errstate(divide='ignore',invalid='ignore'):
        t=(-np.real((A.conj()*B).sum(1))/(abs(B)**2).sum(1))
    den=np.linalg.norm(A+np.clip(np.nan_to_num(t),0.,1.)[:,None]*B,axis=1)
    floor=den-out[0][0]-out[1][0]
    assert floor.min()>0
    return floor,out[0][0],max(o[1] for o in out),max(o[2] for o in out)
def pr_bound(p,c,n,f):
    poles,rows=unwrap(p,c)
    poles=np.r_[poles,0j]
    size=norm(sym(np.vstack((rows,c[2])),n))
    gap=np.maximum(np.maximum(f[:-1,None]-poles.imag,poles.imag-f[1:,None]),0.)
    h=np.diff(f)
    return h**2/4*((gap*gap+poles.real**2)**(-1.5)@size)
def main(check_only):
    if not check_only:assert (RUN/'sealed.json').exists()
    rows=[];mna=[]
    t0=time.perf_counter()
    items=read('a_observations.csv')
    for name in NAMES:
        y,bg=truth(name,F*1e9)
        floor,d,rho,D0=chords(name,F,y,bg)
        ref=norm(y-bg)
        mna.append(dict(object=name,rho=rho,contrast_lower=floor.min(),chord_UB=d.max(),
                        chord_midcheck=D0,chord_rel=(100*d/floor).max()))
        if check_only:continue
        for key in items:
            if key['object']!=name:continue
            with np.load(RUN/'predictions'/(key['token']+'.npz')) as z:
                for m in (('v1','minimal','robust','bic_only','hsv_only') if key['mode']=='clean' else ('minimal','robust')):
                    c,p,n=z[m+'_coeff'],z[m+'_poles'],int(z['n'])
                    yhat=direct(c,p,n)
                    e=norm(yhat-y)
                    d_hat=pr_bound(p,c,n,F)
                    M=100*(np.maximum(e[1:],e[:-1])+d+d_hat)/floor
                    sampled=100*e/ref
                    assert M.max()+1e-9>=sampled.max()
                    i=M.argmax()
                    rows.append(dict(object=name,method=m,mode=key['mode'],grid=sampled.max(),
                        upper=M.max(),gap=M.max()-sampled.max(),i=i,left_GHz=F[i],
                        min_contrast=floor.min(),max_chord_bound_hat=d_hat.max()))
        print(name,round(time.perf_counter()-t0,2),flush=True)
    store('a_mna_bounds.csv',mna)
    print('max rho, max relative chord',max(x['rho'] for x in mna),max(x['chord_rel'] for x in mna))
    if rows:
        store('a_intervals.csv',rows)
        for m in ('minimal','v1','robust'):
            print(m,max(x['upper'] for x in rows if x['mode']=='clean' and x['method']==m))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--circuits-only',action='store_true')
    main(cli.parse_args().circuits_only)
