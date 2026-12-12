"""Calibration and exact derivatives. CPU and GPU share the same fixed quadratic."""
import numpy as np
def coefficients(warm,seed,fit,uniform):
    s=seed.ravel().astype(float)
    w=np.sort(s[s>0])
    assert len(w)>0 and w.sum()>0
    q25,q50,q70=np.interp([.25,.50,.70],np.cumsum(w)/w.sum(),w)
    a=q70*min(1.,float(warm.sum()/w.sum()))
    b=1.-q25/q50
    scale=fit**2/float(s@s)
    return dict(coarse=fit,q25=q25,q50=q50,q70=q70,amplitude=a,separation=b,scale=scale,uniform=uniform)

def quadratic(seed,data,xp):
    n=round(seed.size**(1/3))
    s=seed.reshape((n,n,n))
    a=data['amplitude'];b=data['separation'];lam=data['scale']
    u=xp.clip(s/a,0.,1.)
    p=u*u*(3-2*u)
    target=a*p
    w=data['uniform']*b*b*(2*p-1)**2
    edges=[]
    for k in range(3):
        i=[slice(None)]*3;j=i.copy()
        i[k]=slice(None,-1);j[k]=slice(1,None)
        i=tuple(i);j=tuple(j)
        weight=.5*(p[i]*p[j])**2*xp.exp(-16*(u[i]-u[j])**2)
        edges.append((i,j,weight))
    def laplace(x):
        g=xp.zeros_like(x)
        for i,j,weight in edges:
            response=weight*(x[i]-x[j])
            g[i]+=response;g[j]-=response
        return g
    def hessian(dx):
        v=dx.reshape(s.shape)
        return (lam*((1.+w)*v+laplace(v))).ravel()
    def evaluate(x):
        z=x.reshape(s.shape)
        d=z-s
        r=z-target
        g=laplace(z)
        energy=dict(trust_term=.5*lam*float(xp.sum(d*d)),uniform_term=.5*lam*float(xp.sum(w*r*r)),
                    interior_term=.5*lam*float(xp.sum(g*z)))
        return energy,(lam*(d+w*r+g)).ravel(),hessian
    return evaluate

def verify():
    rng=np.random.default_rng(20261212)
    s=rng.random(64);warm=rng.random(64);x=rng.random(64)
    dx=rng.normal(size=x.shape);dx/=np.linalg.norm(dx)
    result=[]
    for full in [16.,0.]:
        values=coefficients(warm,s,.18,full)
        g=quadratic(s,values,np)
        c,grad,h=g(x)
        e=1.e-5
        p,dp,_=g(x+e*dx)
        m,dm,_=g(x-e*dx)
        fd=(sum(p.values())-sum(m.values()))/(2*e)
        ge=abs(fd-grad@dx)/max(abs(grad@dx),1.e-15)
        he=np.linalg.norm((dp-dm)/(2*e)-h(dx))/np.linalg.norm(h(dx))
        H=np.column_stack([h(row) for row in np.eye(len(x))])
        assert np.allclose(H,H.T,atol=1.e-14)
        lower=np.linalg.eigvalsh(H).min()
        assert ge<1.e-7 and he<1.e-7 and lower>=values['scale']-1.e-12
        result.append(dict(uniform=full,gradient_rel=ge,hessian_rel=he,min_eigenvalue=lower,guarantee=values['scale']))
    return result
if __name__=='__main__':
    import json
    print(json.dumps(verify(),indent=2))

