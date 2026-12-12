"""Bare closed wall. Probe the projected interior Green function at the center."""
from engine import *

def fit(u,y):
    # y = b + a*t + c/(t-d), t=f/f110 - 1.
    h=np.column_stack((u*u,u,np.ones_like(u),y))
    sol=la.lstsq(h,u*y)[0]
    d=sol[-1]
    r=(h[:,:3]@sol[:3])/(u-d)
    return dict(frel=1+d.real,width=d.imag,Q=(1+d.real)/(2*d.imag),res=rel(r,y))
def main():
    a,b,c=DIMS
    f0=.5*np.hypot(1/a,1/b)
    # TM110, Hx ~ ky sin(kx x) cos(ky y), Hy ~ -kx cos(kx x) sin(ky y)
    qskin=K*f0*ETA*(a*b*c/4)*(a**-2+b**-2)/(RS*(b*c/a**2+a*c/b**2+a*b*(a**-2+b**-2)/2))
    u=np.array([-.021,-.012,-.007,-.004,-.002,0,.002,.004,.007,.012,.021])
    rows=[];values=[]
    for nw in [4,6,8]:
        t=time.perf_counter();t0=time.process_time()
        m,_,_=structure(BASE,nw,kind='wall')
        mass=rwg.mass(m);y=[]
        for v in u:
            k=K*f0*(1+v)
            z=rwg.impedance(m,k)+RS*mass
            e=rwg.field(m,k,np.zeros((1,3)))[0,2]
            y.append(e@la.solve(z,e))
        data=fit(u,np.array(y))
        rows.append(dict(n=nw,edges=len(z),analytic=f0,skinQ=qskin,**data,
                         wall_s=time.perf_counter()-t,cpu_s=time.process_time()-t0,peak_MiB=rss()))
        print(rows[-1],flush=True)
        values.append(y)
    table(OUT/'wall.csv',rows)
    np.savez(OUT/'wall.npz',u=u,y=values)
if __name__=='__main__':main()
