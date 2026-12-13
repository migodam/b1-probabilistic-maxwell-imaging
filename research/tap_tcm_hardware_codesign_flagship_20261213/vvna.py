"""Local covariance-weighted two-step Virtual VNA baseline on the fixed S1 acquisition.
Full reciprocal-network fit, then pull back the estimated network with its own Jacobian.
"""
import numpy as np
import scipy.linalg as la
import design as d,hardware as h
R,C=np.triu_indices(12)
ids=np.arange(12)
ii,jj=h.U
def unpack(v):
    a=np.zeros((12,12),complex);a[R,C]=v;a[C,R]=v
    return a
def derivative(i):
    T=.5*(i[:,R,:][:,:,ii]*i[:,C,:][:,:,jj]+i[:,C,:][:,:,ii]*i[:,R,:][:,:,jj]*(R!=C)[None,:,None])
    return T.transpose(0,2,1).reshape(-1,78)
def network(z0,c,y):
    w=np.sqrt(c[2])[:,None]/h.SIG
    y0=h.block(z0,c)[0]
    x=np.zeros(78,complex)
    st=.5
    mu=1.
    hist=[]
    for t in range(50):
        z=z0+unpack(x)
        s,i=h.block(z,c)
        v=((s-y0-y)*w).ravel()
        W=derivative(i)*np.repeat(w,10,axis=0)
        loss=np.vdot(v,v).real+st**2*np.vdot(x,x).real
        H=W.conj().T@W
        b=W.conj().T@v+st**2*x
        if t==0:initial=loss
        trial=x-la.solve(H+(mu+st**2)*np.eye(78),b,assume_a='pos',check_finite=False)
        tz=z0+unpack(trial)
        rv=((h.block(tz,c)[0]-y0-y)*w).ravel()
        candidate=np.vdot(rv,rv).real+st**2*np.vdot(trial,trial).real
        if candidate<loss:
            x=trial;mu*=.4
            if (loss-candidate)/max(loss,1.)<1e-8:break
        else:mu*=8.
    z=z0+unpack(x)
    s,i=h.block(z,c)
    W=derivative(i)*np.repeat(w,10,axis=0)
    # unitary compression of the covariance whitening map
    B=la.qr(W,mode='economic',check_finite=False)[1]
    sv=la.svdvals(B)
    return z,B,[initial,t+1,np.linalg.norm((s-y0-y)*w),sv[0],sv[-1],np.linalg.eigvalsh(z.real)[0]]
def likelihood(z,ec,q,data):
    target,W,info=data
    A=ec.reshape(-1,3,12)
    H=-q*np.einsum('ijk,ijl->kli',A,A,optimize=True)[R,C]
    return W@(z-target)[R,C],W@H
if __name__=='__main__':
    import model
    a=model.model('S1',3.)
    z=a[0]
    cfg=h.config('S1',3.)
    x=np.random.default_rng(61213).normal(size=78)
    d1=derivative(h.block(z,cfg)[1])@x
    d2=((h.block(z+1e-4*unpack(x),cfg)[0]-h.block(z-1e-4*unpack(x),cfg)[0])/2e-4).ravel()
    print('reciprocal network central difference',d.rel(d1,d2))
    assert d.rel(d1,d2)<1.e-6

