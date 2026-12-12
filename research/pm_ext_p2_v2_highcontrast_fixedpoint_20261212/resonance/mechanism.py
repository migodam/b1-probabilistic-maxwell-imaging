"""Independent Schur directional decomposition and 114-mode full spectra, after seal."""
from inverse import *
from bright import paths
from grade import projection
def tr(x,y):return np.vdot(x,y).real
def adj(x):return x.conj().swapaxes(-1,-2)
def slope(op,x0,x1,data,path,fcount):
    h,tau,gamma=path
    v=op.material(x0,20);v1=op.material(x1,20);dv=v1-v
    D=x1-x0
    an,aa=matrices(FREQ[:fcount],op.lam,v,h)
    star=matrices(FREQ[:fcount],op.lam,v1,h)[0]
    alpha=aa[:,None,None]
    R=np.eye(op.k)
    P=R[:,:M]
    L=R-1j*gamma*alpha*v
    def schur(a):
        C=np.broadcast_to(P.T,(fcount,M,op.k)).astype(complex).copy()
        C[:,:,M:]=-solve(a[:,M:,M:],a[:,M:,:M]).transpose(0,2,1)
        return C,C@a[:,:,:M]
    C,A=schur(an);Cs,As=schur(star)
    da=-alpha*dv
    dC=np.zeros_like(C)
    dC[:,:,M:]=-solve(an[:,M:,M:],(C@da[:,:,M:]).transpose(0,2,1)).transpose(0,2,1)
    Ls=Cs@(R-1j*gamma*alpha*v1)
    dA=C@da@C.transpose(0,2,1)
    dL=dC@L+1j*gamma*C@da
    L=C@L
    RA=dA-As+A;RL=dL-Ls+L
    phy=Physics(op,data)
    phy.start(h,tau,fcount,gamma=gamma)
    U=phy.target
    N=U-np.linalg.inv(As)
    B=A@adj(A)+tau*L@adj(L)
    E=I-A@U
    Y=solve(B,E)
    k=tr(Y,(As@adj(A)+tau*Ls@adj(L))@Y)
    hidden=tr(Y,(RA@adj(A)+tau*RL@adj(L))@Y+RA@U)
    noise=tr(Y,As@N)
    value,gradient=phy.calc(v)
    factor=phy.denom
    q=-.5*tr(gradient,dv)*factor
    err=abs(q-k-hidden-noise)/max(abs(q),abs(k)+abs(hidden)+abs(noise),1.e-11)
    fv=abs(value*factor-tr(E,Y))/max(1.e-11,value*factor)
    assert max(err,fv)<2.e-7,(err,fv)
    tvd=tv(x0,20)[1]@D
    assert abs(tvd)<1.e-13
    return dict(h=h,tau=tau,gamma=gamma,nf=fcount,direction=q/factor,
         main=k/factor,hidden=hidden/factor,noise_model=noise/factor,
         sufficient=int(k>abs(hidden)+abs(noise)),down=int(q>0),initial=value,
         identity=err,reduction=fv)
def spectra(op,X):
    eye=np.eye(len(X));a=1+.006j/FREQ
    sp=[]
    for h in (0.,H0,.27,2.55):
        A=matrices(FREQ,op.lam,0.,h)[0]
        G=1/np.diagonal(A,axis1=1,axis2=2)
        def rho(y):return np.max(abs(np.linalg.eigvals(y)),axis=-1)
        born=rho(a[:,None,None]*G[:,:,None]*X)
        cie=[]
        for b in (1.,6.):
            D=solve(eye+b*X,X)
            cie.append(rho(D*(b+a[:,None,None]*G[:,None,:])))
        gamma=.5
        Z=1j*gamma*a[:,None,None]*X
        S=solve(eye-Z,eye+Z)
        U=(G-1j*gamma)/(G+1j*gamma)
        pr=S*U[:,None,:]
        ev=np.linalg.eigvals(pr)
        dr=(eye+pr)*.5
        sv=np.linalg.svd(dr,compute_uv=False)[:,0]
        assert sv.max()<1.+1.e-11
        for j,f in enumerate(FREQ):
            sp.append(dict(h=h,f=f,G=abs(G[j]).max(),Born=born[j],CIE1=cie[0][j],CIE6=cie[1][j],
                PR=abs(ev[j]).max(),DR=abs(.5+.5*ev[j]).max(),DR_norm=sv[j]))
    return sp
def run(cases=('fixed','fresh'),test=False):
    slope_rows=[];spec=[]
    op=Cosine()
    for cohort in cases:
        name='blind' if cohort=='fresh' else 'known'
        if not test:assert (ROOT/name/'sealed.json').is_file()
        for f in sorted((ROOT/cohort/'offline').glob('*.npz')):
            if test and f.stem!='t03':continue
            with np.load(f) as z:
                key=dict(cohort=cohort,target=f.stem,case=str(z['case']),family=str(z['family']),eps=int(z['eps']))
                x0=np.full(20**3,.025)
                x1=projection(z['xs32'].ravel(),32,20)[0]
                data=z['sn32'][:6]
                v=z['V32']
            for count in ([1] if test else [1,6]):
                for version in ('formal','bright'):
                    for method,path in paths(11.).items():
                        if version=='formal':
                            path=(2.55 if 'Port' in method else H0,1. if 'Soft' in method else 0.,.5)
                        slope_rows.append(dict(**key,method=method,version=version,**slope(op,x0,x1,data,path,count)))
            if not test:spec.extend(dict(**key,**s) for s in spectra(op,v))
            print('direction',key['cohort'],f.stem,flush=True)
    if test:
        for r in slope_rows:print(r['version'],r['method'],*(round(r[k],5) for k in ('direction','main','hidden','noise_model')))
    else:
        save_csv(ROOT/'post/directions.csv',slope_rows)
        save_csv(ROOT/'post/spectra.csv',spec)
if __name__=='__main__':run(('fixed',),True) if '--test' in sys.argv else run()

