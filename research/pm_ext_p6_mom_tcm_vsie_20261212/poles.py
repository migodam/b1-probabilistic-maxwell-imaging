"""Empty loaded-port Q from local analytic continuation of the RWG operator, code zero.
All nets have positive net X at f0. Continue that single-frequency realization as series RL.
"""
from inversion import *
from scipy.sparse.linalg import eigs,LinearOperator
from numpy.polynomial import polynomial as poly

def run(name,d):
    start=time.perf_counter();cpu=time.process_time()
    mesh,b,_=structure(d['g']); b=b[:,perm(d['active'])]
    L=loads(d['off'],d['tune'])[0]
    assert L.imag.min()>0
    mass=RS*rwg.mass(mesh)
    def at(t):
        return rwg.impedance(mesh,K*(1+t))+mass+(b*(L.real+1j*(1+t)*L.imag))@b.T
    # f/f0=1+t, Chebyshev grid embedded in the complex disk of interest
    scale=.10
    nd=np.cos(np.arange(9)*np.pi/8)
    values=np.array([at(x*scale) for x in nd])
    def interpolate(ix):
        a=la.inv(poly.polyvander(nd[ix],len(ix)-1))
        return (a@values[ix].reshape(len(ix),-1)).reshape(len(ix),len(b),-1)
    A=interpolate(np.arange(9)); B=interpolate(np.arange(1,8))
    D=poly.polyder(A)/scale
    def ev(aa,t):
        return poly.polyval(t/scale,aa)
    lu=la.lu_factor(A[0])
    op=LinearOperator(A[0].shape,lambda x:la.lu_solve(lu,D[0]@x),dtype=complex)
    raw,v=eigs(op,k=9,which='LM',tol=1e-10,v0=np.random.default_rng(42).normal(size=len(b)))
    rows=[]
    for k,r in enumerate(raw):
        t=-1/r
        if abs(t)>.101:continue
        w=v[:,k]
        for it in range(9):
            a=ev(A,t);da=ev(D,t)
            # bordered Newton with linear normalization fixed at each step
            fix=w.conj()
            mat=np.block([[a,(da@w)[:,None]],[fix[None,:],np.zeros((1,1))]])
            dsol=la.solve(mat,np.r_[-a@w,0.])
            w=w+dsol[:-1];w/=la.norm(w);t+=dsol[-1]
            if abs(dsol[-1])<5e-13 or abs(t)>.11:break
        if not 0<t.imag or abs(t)>.10 or any(abs(t-u['t'])<1e-7 for u in rows):continue
        a=ev(A,t);da=ev(D,t)
        slope=w@da@w
        residual=la.norm(a@w)/la.norm(da@w)
        err=abs(w@ev(B,t)@w/slope)
        overlap=b[:,:4].T@w
        res=100*la.norm(overlap)**2/abs(slope)
        rows.append(dict(arm=name,t=t,poleGHz=3*(1+t.real),imagGHz=3*t.imag,loadedQ=(1+t.real)/(2*t.imag),
                   residual=residual,shift7=err,residue=res,peak_port=res/t.imag,
                   accepted=int(residual<1e-8 and err<.01*t.imag and res/t.imag>1e-3)))
    # Independently assembled, off-node positive real-frequency test
    t=.0127
    def read(a):return np.eye(4)-100*b[:,:4].T@la.solve(a,b[:,:4])
    gap=rel(read(ev(A,t)),read(at(t)))
    for r in rows:del r['t']
    rows.sort(key=lambda a:-a['peak_port'])
    return rows,dict(arm=name,real_check=gap,wall_s=time.perf_counter()-start,
                     cpu_s=time.process_time()-cpu,peak_MiB=rss(),n=len(rows))
if __name__=='__main__':
    rows=[];cost=[]
    for n,d in setup().items():
        result,t=run(n,d);rows.extend(result);cost.append(t)
        print(n,t,result[:2],flush=True)
        if rows:table(OUT/'poles.csv',rows)
        table(OUT/'pole_cost.csv',cost)
