"""Continuous analytic boundaries plus an exhaustive *finite* passive design grid."""
from pathlib import Path
import os,csv
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np
OUT=Path(__file__).resolve().parents[1]/'results'
OUT.mkdir(parents=True,exist_ok=True)
I=np.eye(4)
def store(file,rows):
    with (OUT/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def matrices(q,Y):
    H=np.diag([0.,0.,-.7,-.8]);H[0,1]=H[1,0]=.2
    W=np.diag([1.,0.,.0625,0.])
    a=Y/(1+.25*Y)
    P=H-1j*(I/(2*q)+a[:,None,None]*W)
    G=.05*np.linalg.inv(P)
    return P,G
def grid():
    Y=np.unique(np.array([a+1j*b for a in np.r_[np.linspace(0,4,81),4/9] for b in
        [0,.025,-.025,.05,-.05,.10,-.10,.2,-.2,.5,-.5,1.,-1.,2.,-2.,3.,-3.]
        if a*a+b*b<=16.00000001]))
    rows=[];curves=[];bounds=[]
    for q in (5,20,100,500,2000):
        P,G=matrices(q,Y)
        T=G+.6*I
        eig=np.linalg.eigvals(T)
        rho=np.max(abs(eig),axis=-1)
        poles=np.linalg.eigvals(P[:,:2,:2])
        wid=np.min(-poles.imag,axis=1)
        normg=np.linalg.norm(G,2,axis=(-1,-2))
        norms=[np.ones(len(Y))]
        B=I
        for j in range(1,49):
            B=B@T
            norms.append(np.linalg.norm(B,2,axis=(-1,-2)))
        norms=np.array(norms)
        for x in np.arange(1,12):
            r=x/(1+.6*x)
            R=r*rho
            trajectory=norms*r**np.arange(len(norms))[:,None]
            peak=trajectory.max(axis=0)
            score=R+.065*np.log(peak)
            real=Y.imag==0
            for label,k in [('open',0),('matched',1),('critical',4/9),('max',4),
                    ('real',Y[np.where(real,R,np.inf).argmin()]),('radius',Y[R.argmin()]),
                    ('joint',Y[score.argmin()])]:
                t=np.argmin(abs(Y-k))
                assert abs(Y[t]-k)<1e-10
                rows.append(dict(q=q,chi=x,design=label,re=k.real,im=k.imag,rho=R[t],normG=normg[t],
                    peak=peak[t],peak_k=trajectory[:,t].argmax(),end=trajectory[-1,t],score=score[t],
                    width=wid[t],choices=len(Y)))
                if x in (5,10,11) and q in (20,500,2000):
                    for j,a in enumerate(trajectory[:,t]):
                        curves.append(dict(q=q,chi=x,design=label,k=j,amp=a))
            for w in [0.,.001,.01,.1,.2,.4]:
                d=1/(2*q)
                critical=.05/np.sqrt(1/x**2+1.2/x)
                bounds.append(dict(q=q,chi=x,coupling=w,min_width=critical,
                    wcrit=np.sqrt(max(0.,(critical-d)/2)),open=r*np.hypot(.6,.05/d),
                    y4=r*np.hypot(.6,.05/(d+2*w*w)),
                    born=2*q*x*.05,dr_y4=abs(.5*(1+((1+.25j*x)/(1-.25j*x))*
                       ((.05/(d+2*w*w)-.25)/(.05/(d+2*w*w)+.25))))))
    store('phase.csv',bounds);store('damping.csv',rows);store('power.csv',curves)
def safety():
    # Includes strictly negative loss, true stagnation and changing sign of load benefit.
    rng=np.random.default_rng(89033)
    rows=[]
    for eps in (0.,.004,.011,.06):
        for k in range(6):
            n=18
            H=rng.normal(size=(n,n));H=(H+H.T)*.04
            A=rng.normal(size=(n,7))
            G=H+1j*(.003*A@A.T-eps*np.eye(n))
            x=rng.uniform(0,11,size=n)
            X=np.diag(x*(1+.02j))
            z=(.2+1j)/np.sqrt(1+x);Z=np.diag(z)
            root=np.diag(np.sqrt(z.imag))
            K=G+Z
            L=np.eye(n)+Z.conj()@X
            ki=np.linalg.inv(K)
            i=np.eye(n)
            S=np.linalg.solve(root,(i+Z@X)@np.linalg.inv(L)@root)
            U=np.linalg.solve(root,(G+Z.conj())@ki@root)
            D=(i-S@U)/2
            V=np.linalg.solve(root,K)
            M=1j*ki@root@root@np.linalg.inv(L)
            A=i-X@G
            err=np.linalg.norm(D-V@M@A@np.linalg.inv(V))
            delta=eps/z.imag.min()
            defect=4*delta/(1-delta)**2
            sigma_min=np.linalg.svd(D,compute_uv=False).min()
            nu=np.linalg.eigvalsh((D+D.conj().T)/2).min()
            ns=np.linalg.norm(i-D,2)
            rho=np.max(abs(np.linalg.eigvals(i-D)))
            assert err<1e-12 and np.linalg.norm(U,2)**2<=1+defect+1e-12
            assert ns**2<=1-sigma_min**2+.5*defect+1e-12
            assert nu>=sigma_min**2-defect/4-1e-12
            rows.append(dict(loss_defect=eps,id=k,identity=err,fov_min=nu,fov_bound=sigma_min**2-defect/4,
                rho=rho,dr_norm=ns,dr_bound=np.sqrt(1-sigma_min**2+.5*defect)))
    store('complex_shift.csv',rows)
if __name__=='__main__':grid();safety()
