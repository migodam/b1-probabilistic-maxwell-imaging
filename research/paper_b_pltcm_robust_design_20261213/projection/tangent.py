"""White differential port response and analytic small-circuit uncertainty."""
from geometry import *
def circuit_derivatives(arm,f,c,s,delta_current):
    l,ix,w,t=c
    # 20 x 4 x 4 x 12, one column per physical load impedance.
    sensitivity=delta_current.transpose(0,2,3,1)
    codes,route,_=h.plan(arm,f)
    bank=np.full((20,12),2 if f<=3.01 else (1 if f<3.4 else 0))
    nid=np.arange(20)[:,None]
    bank[nid,h.OTHERS[route]]=codes
    de=h.components(f).real[bank]*.10
    dph=1j*np.deg2rad(1.)*(l*l-2500)/100
    dph[nid,ix]=0.
    esr=sensitivity*de[:,None,None,:]
    phase=sensitivity*dph[:,None,None,:]
    pick=np.eye(12)[ix]
    phase+=1j*np.deg2rad(1.)*s[:,:,:,None]*(pick[:,:,None]+pick[:,None])
    block=np.stack((esr,phase),axis=-1)
    block=block[:,h.U[0],h.U[1],:,:]
    return (block[:,:,:,None,:]*np.eye(3)[bank][:,None,:,:,None]).reshape(20,10,72)
def tangent(arm,f,a,x):
    zx,ec,zp=scatter(arm,f,a,x)
    cfg=h.config(arm,f)
    s0,i0=h.drive(a[0],*cfg[:2])
    sx,ix=h.drive(zx,*cfg[:2])
    def dd(i,z):
        return .5*np.einsum('ksa,tsr,krb->kabt',i,z,i,optimize=True)
    gm=(dd(ix,zp[1])-dd(i0,zp[0]))[:,h.U[0],h.U[1]]
    dc=.5*(ix[:,:,:,None]*ix[:,:,None,:]-i0[:,:,:,None]*i0[:,:,None,:])
    el=circuit_derivatives(arm,f,cfg,sx-s0,dc)
    w=np.sqrt(cfg[2])[:,None]/h.SIG
    B=(np.concatenate((gm,el),axis=-1)*w[:,:,None]).reshape(200,-1)
    A=d.jac(ec,ix,a[3])*np.repeat(w,10,axis=0)
    return A,B
def make_tangent(arm,models,x):
    A,B=zip(*(tangent(arm,f,a,x) for f,a in zip(h.FS,models)))
    return d.real(np.vstack(A)),d.real(np.vstack(B))
def split(B):
    u,s,vt=la.svd(B,full_matrices=False)
    return u,s
def factors(s,method):
    if method=='H':return (s>1.e-6*s[0]).astype(float)
    if method in ('S','A'):return 1.-1/np.sqrt(1+s*s/3)
    if method=='E':return np.zeros_like(s)
    raise ValueError(method)
def apply(u,s,method,X):
    if method=='E':return X
    return X-(u*factors(s,method)[None,:])@(u.T@X)
def full_circuit(arm,f,theta):
    # Independent finite change using branch reflection, before differentiation.
    l,ix,w,t=h.config(arm,f)
    codes,r,_=h.plan(arm,f)
    ids=h.OTHERS[r];phase=np.ones((len(codes),4),complex)
    for j in range(12):
        active=ix==j
        passive=ids==j
        k=np.full(len(codes),2 if f<=3.01 else (1 if f<3.4 else 0))
        k[passive.any(1)]=codes[passive]
        resistance=h.components(f)[k].real
        l[:,j]+=.10*resistance*theta[j,k,0]
        scale=np.exp(1j*np.deg2rad(theta[j,k,1]))
        phase[active]=scale[active.any(1)]
        ok=passive.any(1);a=l[ok,j]
        refl=(a-50)/(a+50)*scale[ok]
        l[ok,j]=50*(1+refl)/(1-refl)
    return (l,ix,w,t,phase)
def full_y(a,x,cfg):
    z,_,_=inv.wave(a,x)
    return ((ins.received(z,cfg)-ins.received(a[0],cfg))*np.sqrt(cfg[2])[:,None]/h.SIG).ravel()
def check(arm,f):
    start=d.clock()
    loc=prefix(arm,f)
    assert (loc/'assembly_v2.json').is_file()
    a=model.model(arm,f)
    x=d.ball(8)
    rng=np.random.default_rng(330011)
    dth=rng.uniform(-1,1,120)
    dx=rng.uniform(-1,1,len(x))*x
    A,B=tangent(arm,f,a,x)
    eps=3.e-5
    tests={}
    for side in (-1,+1):
        step=side*eps
        g=perturb(geom(arm),dth[:48].reshape(12,4)*step)
        box=d.Box(g,f)
        q=(*box.fields(8,True),box.q)
        del box
        c0=full_circuit(arm,f,np.zeros((12,3,2)))
        c=full_circuit(arm,f,dth[48:].reshape(12,3,2)*step)
        tests[side]={'geom':full_y(q,x,c0),'el':full_y(a,x,c),'all':full_y(q,x,c),
                     'mat':full_y(a,x+step*dx,c0)}
        del q
    expected={'geom':B[:,:48]@dth[:48],'el':B[:,48:]@dth[48:],'all':B@dth,'mat':A@dx}
    err={k:d.rel((tests[1][k]-tests[-1][k])/(2*eps),v) for k,v in expected.items()}
    info=dict(arm=arm,f=f,step=eps,**err,**d.runtime(start))
    print(info,flush=True)
    d.dump(DATA/f'fd_{arm}.json',info)
    assert max(err.values())<5.e-5,(err,'check quadrature changes')
if __name__=='__main__':
    for arm in ARMS:check(arm,3.15)
