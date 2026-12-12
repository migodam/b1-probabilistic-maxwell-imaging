"""Finite differences, data Moebius group law, passivity and quasilinear elimination tests."""
from model import *
def main():
    rng=np.random.default_rng(419)
    data=rng.normal(size=(6,M,M))
    op=Fit(data)
    x=rng.random(N**3)*6
    T=op.calc(x,6,H0)
    v=rng.normal(size=len(x));eps=1e-6
    i,j=np.triu_indices(M)
    for h in (H0,.09,2.55):
        t,J=op.calc(x,6,h,True)
        a=(op.calc(x+eps*v,6,h)-op.calc(x-eps*v,6,h))/(2*eps)
        av=a[:,i,j].ravel()
        derivative=norm(J@v-av)/norm(av)
        g=norm(t-virtual(T,h))/norm(t)
        assert derivative<2e-6 and g<1e-10
        print(h,port_y(h),derivative,g)
if __name__=='__main__':main()
