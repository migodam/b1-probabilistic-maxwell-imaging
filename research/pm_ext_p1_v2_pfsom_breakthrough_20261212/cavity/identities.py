"""Independent volume, network, differential and finite-secant checks. No labels."""
from common import *
from network import upper_jac,real_rows
import csv
def relative(a,b):
    return float(np.linalg.norm(a-b)/max(1e-30,np.linalg.norm(b)))
def checks(g):
    study=study_for(g)
    A=study.arrays['p4_active']; Gm=study.arrays[COND+'_gamma']
    S0,B,C,G,Q=effective_waves(study.model,A)
    b=np.vdot(B.T,C)/normsq(B)
    L0=relative(C,b*B.T)
    a=read_npz(CACHE/'witness'/f'{g}_coded_weak.npz')
    x,y=a['x'],a['y']
    def fields(x):
        j=solve_current(B,G,x)
        E=B+G@j;S=S0+C@j;W=load_transfer(S,A,Gm)
        return j,E,S,W,load(S,A,Gm)[0]
    j,E,S,W,F=fields(x)
    jy,Ey,Sy,Wy,Fy=fields(y)
    ex=E@W;ey=Ey@Wy
    diff=b*ex.transpose(0,2,1)@(vscale(y-x)*ey)
    e=ex.reshape(len(W),-1,3,len(A))
    d=b*np.einsum('kqti,kqtj->kijq',e,e)
    V=real_rows(upper_jac(d))
    rng=np.random.default_rng(20261212)
    t=rng.normal(size=j.shape)+1j*rng.normal(size=j.shape)
    ju=jy+.025*t*(np.linalg.norm(jy)/np.linalg.norm(t))
    h=ju-vscale(x)*(B+G@ju)
    Su=S0+sym(C@ju)
    Wu=load_transfer(Su,A,Gm)
    Fu=load(Su,A,Gm)[0]
    prediction=W.transpose(0,2,1)@sym(b*E.T@h)@Wu
    # Local reciprocal rank check, profile a single interface with independent KKT.
    k=V/study.contract['conditions'][COND]['thermal_sigma']
    from inverse import _material_problem
    L=_material_problem(study.model,.12,(0.,4.),.75,.55)[-1]
    R=L.T@L
    M=R+k.T@k
    v=np.zeros(len(x));v[len(x)//2:len(x)//2+2]=[1,-1]
    def minim(H):
        z=np.linalg.solve(H,v)
        return z/(v@z)
    c0=minim(R); c=minim(M)
    gain=c@M@c-c0@R@c0
    cost=normsq(k@c)+normsq(L@(c-c0))
    out=dict(geometry=g,reciprocity=L0,network=relative(F,a['F']),current=relative(j,vscale(x)*E),
             secant=relative(diff,Fy-F),differential=relative(V,a['kw']),
             raw_correction=relative(b*E.T@h,C@(ju-j)),loaded_correction=relative(prediction,Fu-F),
             profile_identity=abs(cost/gain-1.),linear_vs_exact=relative(V@(y-x),np.r_[upper(Fy-F).real.ravel(),upper(Fy-F).imag.ravel()]))
    print(out,flush=True)
    assert max(z for k,z in out.items() if k not in ('geometry','linear_vs_exact'))<1e-7
    return out
if __name__=='__main__':
    with threadpool_limits(limits=1):rows=[checks(g) for g in GEOS]
    p=HERE/'evidence'/'identities.csv';p.parent.mkdir(exist_ok=True)
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

