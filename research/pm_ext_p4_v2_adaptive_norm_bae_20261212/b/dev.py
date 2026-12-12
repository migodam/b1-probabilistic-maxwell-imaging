"""Independent design pilot. No test labels, measurements or realized switch errors."""
from common import *
from itertools import product
from scipy.linalg import block_diag
def run():
    t=wall()
    rng=np.random.default_rng(2612129001)
    codes=rng.integers(0,3,(20,8))
    act=np.array([0,2,4,6])
    qs=np.repeat(np.arange(3)[:,None],8,axis=1)
    cov=[]
    out=[]
    jb=[];jx=[]
    for i,f in enumerate(FREQ):
        base=loads(qs,f)
        d=np.array([np.log(loads(qs,f,np.tile(c,(8,3,1)))/base)[:,0] for c in product((.995,1.005),repeat=3)])
        m=model(f)
        xx=design.material(m,-1)
        S,dS=inv._scattering(m,xx.ravel(),True)
        g=loads(codes,f)
        q,dq=load(S,act,g,dS)
        chart=clean_plane(f)
        w,dw=chart.predict(q,dq)
        scale=timing()['thermal_sigma']
        A=real_rows(upper_jac(dw))/scale
        B=loggamma_jac(S,act,g,codes,chart,q)/scale
        raw0=chart.predict(load(inv._scattering(m,np.zeros(N),False)[0],act,g)[0])[0]
        ratio=bridge.rms(upper(w-raw0))/(np.sqrt(2)*scale)
        jb.append(B);jx.append(A)
        T=design_phase([f])*PHI
        v=rng.normal(size=8)
        def perturbed(h):
            shifted=g*np.exp(1j*PHI*h*f*v[None,:])
            return inv._real(upper(chart.predict(load(S,act,shifted)[0])[0]))/scale
        fd=(perturbed(1e-4)-perturbed(-1e-4))/2e-4
        error=np.linalg.norm(fd-B@T@v)/np.linalg.norm(fd)
        assert error<1e-6
        for s in range(3):
            out.append(dict(ghz=3*f,state=s,max_component_logamp=np.max(abs(d.real[:,s])),
              max_component_deg=np.rad2deg(np.max(abs(d.imag[:,s]))),signal_sigma=ratio,fd_rel=error))
    for F in [1,2,3]:
        A=np.vstack(jx[:F]);B=block_diag(*jb[:F])@design_phase(FREQ[:F])*PHI/np.sqrt(3)
        _,stat=event_model(A,B)
        cov.append(dict(freq=F,**stat))
    write_csv(OUT/'b_dev_geometry.csv',cov)
    write_csv(OUT/'b_dev_bound.csv',out)
    print(out,cov,'pilot seconds',wall()-t)
if __name__=='__main__':run()
