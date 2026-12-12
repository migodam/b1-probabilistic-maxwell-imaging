"""Modal CIE-I with exact variable projection, not an FFT baseline."""
from model import *
def cie(op,x,count,obs,beta,deriv):
    v=(x@op.v).reshape(op.k,op.k)
    a,alpha=matrices(FREQ[:count],op.lam,0.,H0)
    G=1./np.diagonal(a,axis1=1,axis2=2)
    B=np.eye(op.k,M)
    k=op.k
    inc=G[:,:,None]*B
    p0=np.zeros_like(inc)
    p0[:,:M]=obs/G[:,:M,None]-np.eye(M)
    U=np.linalg.inv(np.eye(k)+beta*v)
    V=v[None,:,:]*alpha[:,None,None]
    L=U@(np.eye(k)-V*G[:,None,:])
    rhs=(U@V)@inc
    Lb=L[:,:,M:]
    q,r=np.linalg.qr(Lb,mode='reduced')
    qh=q.conj().swapaxes(1,2)
    p0[:,M:]=np.linalg.solve(r,qh@(rhs-L@p0))
    err=L@p0-rhs
    if not deriv:return err
    # q-dependent part of the Jacobian is orthogonal to err. The approximation
    # below gives the exact reduced gradient and the projected GN metric.
    F=(inc+G[:,:,None]*p0)*alpha[:,None,None]+beta*err
    P=U-q@(qh@U)
    J=-(P[:,:,None,:,None]*F.swapaxes(1,2)[:,None,:,None,:]).reshape(-1,k*k)
    return err,J.real@op.v.T+1j*(J.imag@op.v.T)
def test():
    rng=np.random.default_rng(99)
    z=rng.normal(size=(6,M,M))+.01j*rng.normal(size=(6,M,M))
    op=Fit(z)
    x=rng.uniform(.03,10,size=N**3)
    d=rng.normal(size=len(x))
    d/=norm(d)
    O=op.calc(x+.03*d,6,H0)+.0003*z
    for beta in (1.,6.):
        err,J=cie(op,x,6,O,beta,True)
        h=1e-5
        f1=norm(cie(op,x+h*d,6,O,beta,False))**2
        f2=norm(cie(op,x-h*d,6,O,beta,False))**2
        exact=2*np.vdot(err.ravel(),J@d).real
        diff=abs((f1-f2)/(2*h)-exact)/abs(exact)
        point=norm(cie(op,x,6,op.calc(x,6,H0),beta,False))
        print('beta, gradient rel, exact check',beta,diff,point)
        assert diff<1e-5 and point<1e-9
if __name__=='__main__':test()
