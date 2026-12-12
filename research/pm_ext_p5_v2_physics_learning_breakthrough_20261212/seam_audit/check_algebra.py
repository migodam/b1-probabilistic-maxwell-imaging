"""Small independent checks of loaded derivatives, constraints and Gaussian conventions."""
import numpy as np
from scipy.optimize import lsq_linear
from numerics import tangent_columns,directional_impedance,terminal_direction,solve_step,hypothesis,upper,A,B


def check():
    rng = np.random.default_rng(130012)
    def complex_normal(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    n = 19
    Q = complex_normal(18,18)
    Z = np.eye(18)+.012*(Q+Q.T)
    T = complex_normal(18,3,n)
    factor = .005-.01j
    gamma = .55*np.exp(2j*np.pi*rng.random(size=(24,12)))
    d = rng.uniform(-.3,.3,size=n)
    M = directional_impedance(T,factor,d)
    def wave(z):
        P = np.linalg.inv(z[:16,:16]+np.eye(16))
        S = np.zeros((18,18),complex)
        S[:16,:16] = np.eye(16)-2*P
        S[16:,:16] = z[16:,:16]@P
        code,h = [],[]
        for g in gamma:
            U = np.eye(16,dtype=complex)
            U[B] -= g[:,None]*S[B,:16]
            L = np.linalg.solve(U,np.eye(16)[:,A])
            code.append(S[A,:16]@L)
            h.append(S[16:,:16]@L)
        return S,upper(np.array(code)),np.array(h).reshape(-1)
    S,_,_ = wave(Z)
    tangent = tangent_columns(S,gamma,T,factor)
    dc,dh = terminal_direction(S,gamma,M)
    e = 2.e-5
    shift = np.zeros_like(Z)
    shift[:,:16] = M
    _,cp,hp = wave(Z+e*shift)
    _,cm,hm = wave(Z-e*shift)
    def rel(x,y):
        return float(np.linalg.norm(x-y)/np.linalg.norm(y))
    tol = [rel(tangent@d,dc),rel((cp-cm)/(2*e),dc),rel((hp-hm)/(2*e),dh)]
    assert tol[0]<1.e-12 and max(tol[1:])<1.e-7
    J = rng.normal(size=(39,n))@rng.normal(size=(n,n))
    r = rng.normal(size=39)
    x = rng.uniform(-.3,.3,n)
    lo,hi=-.3-x,.3-x
    dx,meta = solve_step(J,r,lo,hi)
    ref = lsq_linear(np.vstack((J,np.eye(n)*np.sqrt(meta['damping']))),np.r_[r,np.zeros(n)],
                     bounds=(lo,hi),method='bvls',tol=1.e-13)
    discrepancy = rel(dx,ref.x)
    assert discrepancy<1.e-8
    stats = hypothesis(np.array([1.+1j]),1.)
    assert abs(stats['rms_sigma']-1.)<1.e-12 and abs(stats['bayes']-.23975006109347674)<1.e-12
    print(dict(column_error=tol[0],coded_fd_error=tol[1],h1_fd_error=tol[2],
               box_error=discrepancy,normalized_pg=meta['normalized_pg'],bayes=stats['bayes']))


if __name__=='__main__':
    check()
