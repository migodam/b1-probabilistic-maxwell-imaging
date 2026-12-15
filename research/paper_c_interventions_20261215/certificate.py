"""Sufficient exclusion of one discrete branch. All spectral radii are absolute, not percentages."""
from fixed_lc import *
def op(x):return np.linalg.norm(x,ord=2,axis=(-2,-1))
def bound(mbad,y,w,s,epsilon):
    # Use an exactly reciprocal nominal inverse chart to center the ball.
    # Numerical residual included. See THEORY_ZH.md for the exact-arithmetic statement.
    a,b,c,e=blocks(mbad);L=-2*t(inv(e));T0=sym(c@inv(L));C=T0@L;W=sym(b@inv(e))
    m=block(L+W@C,W@e,C,e)
    hat=wave(m[:,None],y)
    r=op(hat-sym(w))+epsilon
    dis=hat[:,1:]-hat[:,:1]
    wnorm=op(inv(dis))
    de=r[:,1:]+r[:,:1]
    safe=(wnorm*de<1).all(1)
    rb=wnorm**2*de/np.maximum(1-wnorm*de,1.e-30)
    g=y[0,1,0,0];lam=.95;k=.47;delta=1j*(s-1/s)
    gg=np.array([-4*g,4*g,0]);tt=np.array([-1,2,0])
    xx=(2*lam*(lam+k*delta)/k)[:,None]*(np.array([0,0,1])-tt+gg/(2*lam))
    zz=delta[:,None]*gg-xx
    def weighted(v):return np.sum(abs(v)*rb,axis=1)
    rG=weighted(gg);rR=weighted(gg-2*tt)
    H=lc(s)[1];H=np.stack([H,H[:,::-1]*np.array([-1,1])],axis=2)
    rx=weighted(xx);rz=weighted(zz)
    nrm=np.sum(abs(e@H)**2,axis=1)
    radii=np.stack([rx,rz],axis=1);p=nrm-radii
    valid=safe&(p>0).all(axis=1)
    rE=np.linalg.norm(radii/np.sqrt(np.maximum(p,1e-30)),axis=1)*op(inv(H))
    G=e@t(e);R=G-2*T0;Z=inv(R);Q=Z@e
    # If both possible transmissions are contractions, kappa |det(T)| <= 1.
    # |det T| = 4 sqrt(|det G|)/|det R|.
    detmin=4*np.sqrt(np.prod(np.maximum(0,np.linalg.svd(G,compute_uv=False)-rG[:,None]),axis=1))/np.prod(np.linalg.svd(R,compute_uv=False)+rR[:,None],axis=1)
    ratio=(s+1)/abs(s-1)*detmin
    detcert=safe&(ratio>1+1e-9)
    # Second, branch-specific perturbations of the composite scattering blocks.
    gap=1-op(Z)*rR
    valid&=(gap>0)
    zn=op(Z)/np.maximum(gap,1.e-30)
    dq=zn*(rE+rR*op(Q))
    rr=r[:,0]+2*op(Z)*rR*zn
    hh=2*(rE*op(Q)+(op(e)+rE)*dq)
    loss=(rr+hh+np.sqrt((rr-hh)**2+16*dq**2))*.5
    smax=snorm(m)
    # A low-dimensional uniform bound over the alternative branch, even under adversarial noise.
    lower=np.where(valid,np.maximum(smax-loss,2*(op(Q)-dq)),0.)
    return detcert,lower>1+1.e-9,lower,ratio
def twins():
    rows=[]
    for s in [.8,.95,1.05,1.2,2.,3.]:
        y,u=lc(np.array([s]));P=np.stack([u[0],u[0,::-1]*[-1,1]],1)
        D0=P@np.diag([1,-1])@inv(P)
        gam=.8/np.linalg.norm(D0,2);N0=block(gam*I,0*I,0*I,I/gam)@C0
        M=N0@block(D0,0*I,0*I,D0)
        J=np.array([[.8,.11],[.11,1.22]])
        rows.append(dict(s=s,attenuation=gam,kappa=np.linalg.norm(D0,2),first=snorm(N0),second=snorm(M),
             agreement=norm(wave(M,y[0])-wave(N0,y[0])).max(),check=norm(wave(M,J)-wave(N0,J))))
    write('passive_pair.csv',rows)
def run():
    twins();rows=[];total=[]
    for key in KEYS:
        for label in ['fixed','band']:
            f=f'lc_{key}_{label}_1.npz'
            data=unpack(D/'legal'/f);out=unpack(D/'pred'/f)
            y=lc(data['s'])[0]
            for eps in [0.,1.e-4,2.e-4,4.e-4,6.e-4,1.e-3]:
                tic=tick()
                det,branch,low,ratio=bound(out['other'],y,data['w'],data['s'],eps)
                wall,cpu=tick()-tic
                total.append(dict(key=key,label=label,radius=eps,N=len(det),diameter=sum(det),exclude=sum(branch),
                           union=sum(det|branch),wall=wall,cpu=cpu))
                if eps==4e-4:
                    for j,(a,b) in enumerate(zip(det,branch)):
                        rows.append(dict(key=key,label=label,f_Hz=data['f'][j],s=data['s'][j],radius=eps,diameter=int(a),exclude=int(b),ratio=ratio[j],minimum=low[j]))
    write('cert.csv',total);write('cert_frequency.csv',rows)
if __name__=='__main__':run()
