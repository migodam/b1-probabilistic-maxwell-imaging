"""A six-face surface admittance solve on top of a lossless rectangular PEC resolvent.

The only time convention here is exp(-i omega t). Length unit 0.1 m, f in GHz.
For a specified tangential field d=n x E all six faces supply empty Maxwell
solutions. K maps d to the tangential curl. C is minus their volume trace.
The reaction is i*k*z*C.T@(I+i*z*K/k)^-1@C where z=Z_s/Z_vac.
"""
from pathlib import Path
import sys, time, resource
import numpy as np
from numpy.linalg import norm
from scipy.linalg import lu_factor, lu_solve
from scipy.constants import mu_0, c
from design import D, fld, L0, R, freq, save
import dyad

ETA=mu_0*c
def geometry(L):
    x,y,z=L
    px,py=np.pi/x,np.pi/y
    k=np.hypot(px,py)
    u=4*px**2/x+4*py**2/y+2*k**2/z
    return k,u
def sigma_q(L=L0,q=300.):
    k,u=geometry(L)
    Rs=ETA*k**3/(q*u)
    return np.pi*freq(L)*1e9*mu_0/Rs**2
SIGMA={'cu':5.8e7,'surf300':sigma_q()}
def ratio(f,metal):
    return (1-1j)*np.sqrt(np.pi*f*1e9*mu_0/SIGMA[metal])/ETA

def fourier(L,pos,w,ix,d,n,sine):
    p=n*np.pi/L[d]
    v=w[ix,d,None]
    z=pos[ix,d,None]*p
    a=np.sqrt(np.where(n,2.,1.)*v/L[d])*np.sinc(v*p/(2*np.pi))
    return a*(np.sin(z) if sine else np.cos(z))

def face_modes(L,N):
    # Directed face (+/- normal), test polarization l and two tangential integers.
    h=[]
    for a in range(3):
        for s in (-1,1):
            for l in range(3):
                if a==l: continue
                b=3-a-l
                for m in range(1,N+1):
                    for n in range(N+1):
                        q=[0,0,0]
                        q[l],q[b]=m,n
                        h.append((a,s,l,b,*q))
    return np.asarray(h)

class WallBasis:
    def __init__(self,pos,w,pol,L,order=6):
        self.L=L=np.asarray(L,float)
        self.N=order
        self.pos=pos=np.asarray(pos)
        w=np.asarray(w,float)
        self.w=w=np.broadcast_to(w[:,None] if w.ndim==1 else w,pos.shape)
        self.pol=pol=np.asarray(pol)
        self.m=face_modes(L,order)
        a,s,l,b=self.m[:,:4].T
        n=self.m[:,4:]
        self.p=p=np.pi*n/L
        self.i=np.arange(len(a))
        i=self.i
        # Same normal axis. At common tangential indices the action is 2 by 2.
        u,v=np.nonzero((a[:,None]==a) & np.all(n[:,None]==n,axis=2))
        self.same=(u,v,s[u]==s[v],l[u]==l[v],p[u,l[u]]*p[v,l[v]])
        # Different walls. One tangential index must coincide.
        u,v=np.nonzero((a[:,None]!=a))
        d=3-a[u]-a[v]
        use=n[u,d]==n[v,d]
        u,v=u[use],v[use]
        def surface(i,j):
            n0=n[j,a[i]]
            return np.sqrt(np.where(n0,2.,1.)/L[a[i]])*np.where((s[i]==1)&(n0%2==1),-1.,1.)
        self.cross=(u,v,l[u]==l[v],p[u,l[u]]*p[v,l[v]],np.sum((p[u]+np.eye(3)[a[u]]*p[v,a[u],None])**2,axis=1),surface(u,v)*surface(v,u))
        # Volume pairing. Cache both drive polarities at each set of transverse labels.
        self.parts=[]
        for k in range(0,len(a),order*(order+1)):
            j=i[k:k+order*(order+1)]
            A,S,P,B=self.m[k,:4]
            sign=S*(1 if (P-A)%3==2 else -1)  # s*epsilon_{lab}
            t=norm(p[j],axis=1)**2
            for d in (A,B):
                ix=np.flatnonzero(pol==d)
                if not len(ix): continue
                factor=-sign*fourier(L,pos,w,ix,P,n[j,P],True)*fourier(L,pos,w,ix,B,n[j,B],d==A)
                r=pos[ix,A] if S==1 else L[A]-pos[ix,A]
                # u=sin(gamma*r)/sin(gamma*L). du/dx=S*gamma*cos(gamma*r)/sin(gamma*L).
                self.parts.append((j,ix,L[A],r[:,None],w[ix,A,None],t,
                         (factor*(-S*p[j,B]) if d==A else factor)*np.sqrt(w[ix,A,None]),d==A))
        self.peak={}
    def K(self,k):
        p=self.p
        a=self.m[:,0]
        g=np.emath.sqrt(k*k-(p*p).sum(1))
        z=g*self.L[a]
        K=np.zeros((len(g),len(g)),complex)
        i,j,same,ident,plpr=self.same
        K[i,j]=((k*k*ident-plpr)/(g*np.sin(z))[i])*np.where(same,np.cos(z)[i],1.)
        i,j,ident,plpr,p2,fac=self.cross
        K[i,j]=fac*(plpr-k*k*ident)/(p2-k*k)
        return K
    def C(self,k):
        out=np.zeros((len(self.m),len(self.pos)))
        for j,ix,L,r,w,t,q,deriv in self.parts:
            g=np.emath.sqrt(k*k-t)
            h=w*g/2
            z=(np.sin(h)/h)/np.sin(g*L)
            z*=np.cos(r*g)/g if deriv else np.sin(r*g)
            out[np.ix_(j,ix)]=(q*z.real).T
        return out
    def add(self,raw,f,metal):
        """Add a conducting-wall reaction to the real, lossless open kernel in place."""
        k=np.pi*f/1.49896229
        z=ratio(f,metal)
        K=self.K(k)
        C=self.C(k)
        W=K*(1j*z/k)
        W.flat[::len(W)+1]+=1.
        X=lu_solve(lu_factor(W,check_finite=False),np.asfortranarray(C,dtype=complex),overwrite_b=True,check_finite=False)
        ix=np.arange(min(18,X.shape[1]))-min(18,X.shape[1])
        err=norm(W@X[:,ix]-C[:,ix])/norm(C[:,ix])
        self.peak=dict(Ksym=norm(K-K.T)/norm(K),Cerr=err)
        X*=1j*k*z
        size=len(raw)
        # Real x complex BLAS with bounded storage. Keep both triangles for a reciprocity check.
        rhs=np.ascontiguousarray(X).view(np.float64)
        for n in range(0,size,384):
            j=slice(n,n+384)
            raw[j]+=(C[:,j].T@rhs).view(np.complex128)
        return raw

def raw_wall(pos,w,pol,L,f,metal,order=6):
    f=np.atleast_1d(f)
    basis=WallBasis(pos,w,pol,L,order)
    for raw,j in zip(dyad.operators(pos,w,pol,L,np.pi*f/1.49896229,1.,level=1),f):
        yield basis.add(raw,j,metal)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
OUT=D/'data/walls'
TAB=D/'tables'
def blank(raw):
    T=raw[-18:,-18:]+np.eye(18)/3
    return T[:,:16]@np.linalg.inv(np.eye(16)-1j*fld.H0*T[:16,:16])
def acquire(i,order=6):
    from specimens import material
    start=time.perf_counter()
    x=material('H',i)
    pos,w,pol,L=fld.basis(16,mask=x>0)
    B=WallBasis(pos,w,pol,L,order)
    fs=freq(L)*R
    gen=dyad.operators(pos,w,pol,L,np.pi*fs/1.49896229,1.,level=1)
    meta={m:{'T':[],'T0':[],'log':[]} for m in SIGMA}
    init=time.perf_counter()-start
    for j,f in enumerate(fs):
        t=time.perf_counter()
        G=next(gen)
        t0=time.perf_counter()-t
        for m in SIGMA:
            t=time.perf_counter()
            g=B.add(G.copy() if m=='cu' else G,f,m)
            dt=time.perf_counter()-t
            a=time.perf_counter()
            T,e=fld.direct(g,x[x>0],fld.loss(f)[0])
            solve=time.perf_counter()-a
            T0=blank(g)
            z=meta[m]
            z['T'].append(T);z['T0'].append(T0)
            sym=norm(T[:16]-T[:16].T)/norm(T[:16])
            power=np.linalg.svd(fld.cal(T),compute_uv=False)[0]
            assert sym<1.e-8 and power<=1+1.e-8,(m,j,sym,power)
            z['log'].append([f,t0,dt,solve,time.perf_counter()-t,e,sym,power,B.peak['Cerr'],B.peak['Ksym'],rss()])
            print('H%02d'%i,m,j,'pec %.3f wb %.3f lu %.3f'%(t0,dt,solve),'res %.3g sym %.3g'%(e,sym),'MB %.2f'%rss(),'elapsed %.1f'%(time.perf_counter()-start),flush=True)
            del g
        del G
    elapsed=time.perf_counter()-start
    for m in SIGMA:
        z=meta[m]
        wall=init/2+sum(row[1]/2+row[4] for row in z['log'])
        save(OUT/(m+'_H%02d.npz'%i),f=fs,wall=wall,pair_wall=elapsed,init=init,dof=len(pos),order=order,metal=m,**z)
    print('finished',i,elapsed,flush=True)
def timing():
    rows=[]
    names='GHz shared_pec_s surface_s volume_s single_s max_relative_residual reciprocity max_sv_S boundary_residual Ksym peak_MiB'.split()
    for i in range(1,7):
        for m in SIGMA:
            with np.load(OUT/(m+'_H%02d.npz'%i)) as z:
                np.testing.assert_allclose(z['f'],freq(L0)*R,rtol=1e-12,atol=1e-12)
                assert str(z['metal'])==m and z['T'].shape==z['T0'].shape==(11,18,16)
                assert np.isfinite(z['T']+z['T0']).all() and z['log'].shape==(11,11)
                assert np.all(z['log'][:,[5,6,8,9]]<1.e-8) and np.max(z['log'][:,7])<1.+1.e-8
                for j,a in enumerate(z['log']):
                    rows.append(dict(target='H%02d'%i,metal=m,tone=j,order=int(z['order']),dof=int(z['dof']),
                                **dict(zip(names,a)),pair_setup_s=float(z['init']) if m=='cu' and not j else '',
                                pair_wall_s=float(z['pair_wall']) if m=='cu' and not j else ''))
    fld.save_csv(TAB/'wall_forward.csv',rows)

def direct_trace(B,k,M=4096):
    """Independent PEC normal-index sum for C. Used on the 18 finite test ports only."""
    L=B.L
    idx=np.arange(M+1)
    out=np.zeros((len(B.m),len(B.pos)))
    for a in range(3):
        p=idx*np.pi/L[a]
        for s in [-1,1]:
            use=np.where((B.m[:,0]==a)&(B.m[:,1]==s))[0]
            den=norm(B.p[use],axis=1)[:,None]**2+p*p-k*k
            wall=np.sqrt(np.where(idx,2.,1.)/L[a])*(np.where(idx%2,-1.,1.) if s==1 else 1.)
            for d in range(3):
                ix=np.flatnonzero(B.pol==d)
                h=fourier(L,B.pos,B.w,ix,a,idx,d!=a)
                U=(wall/den)@((h*(1. if d==a else p))).T
                for l in [t for t in range(3) if t!=a]:
                    if d==l:continue
                    b=3-l-a
                    j=np.where(B.m[use,2]==l)[0]
                    n=B.m[use[j],4:]
                    z=fourier(L,B.pos,B.w,ix,l,n[:,l],True)*fourier(L,B.pos,B.w,ix,b,n[:,b],d==a)
                    v=np.cross(np.eye(3)[a],np.eye(3)[b])[l]
                    out[np.ix_(use[j],ix)]=U[j]*z.T*v*(-B.p[use[j],b,None] if d==a else 1.)
    return out

def quadrature_K(B,k,nq=32):
    """Project sampled tangential traces of analytic full Maxwell fields on all faces."""
    from scipy.special import roots_legendre
    xn,wn=roots_legendre(nq)
    L=B.L; m=B.m; p=B.p; a,s,l,b=B.m[:,:4].T
    K=np.zeros((len(m),len(m)))
    H=np.zeros_like(K)
    for d in range(3):
        for t in (-1,1):
            ix=np.where((a==d)&(s==t))[0]
            u,v=(d+1)%3,(d+2)%3
            pos=np.zeros((nq**2,3))
            pos[:,d]=L[d]*(t+1)/2
            pos[:,u]=np.repeat(.5*L[u]*(xn+1),nq)
            pos[:,v]=np.tile(.5*L[v]*(xn+1),nq)
            weight=np.outer(wn,wn).ravel()*.25*L[u]*L[v]
            c=lambda r: np.cos(pos[:,r]*p[B.i,r])*np.sqrt(np.where(p[B.i,r]>0,2.,1.)/L[r])
            h=lambda r: np.sin(pos[:,r]*p[B.i,r])*np.sqrt(2./L[r])
            pl=p[B.i,l]
            pb=p[B.i,b]
            g=np.emath.sqrt(k*k-pl**2-pb**2)
            r=np.where(s==1,pos[:,a],L[a]-pos[:,a])
            z=(np.sin(g*r)/np.sin(g*L[a])).real
            dz=(s*g*np.cos(g*r)/np.sin(g*L[a])).real
            V=np.zeros((len(pos),len(m),3))
            W=np.zeros_like(V)
            sign=np.cross(np.eye(3)[a],np.eye(3)[b])[B.i,l]
            qg=(k*k-pl**2-pb**2)
            V[:,B.i,b]=s*sign*h(l)*c(b)*z
            V[:,B.i,a]=-s*sign*pb/qg*h(l)*h(b)*dz
            V=np.cross(t*np.eye(3)[d],V)
            W[:,B.i,a]=-s*pl*c(l)*c(b)*z
            W[:,B.i,l]=s*(1+pb**2/qg)*h(l)*c(b)*dz
            W[:,B.i,b]=-s*pl*pb/qg*c(l)*h(b)*dz
            adj=(h(l)*c(b)*weight[:,None]).T
            for proj in [u,v]:
                sl=ix[l[ix]==proj]
                K[sl]=adj[sl]@W[:,:,proj]
                H[sl]=adj[sl]@V[:,:,proj]
    return K,H

def resonance(B,metal):
    """Analytic continuation of the Schur complement at the simple 110 pole."""
    L=B.L
    k0,U=geometry(L)
    # u is the trace of the curl of the normalized z-polarized 110 eigenmode.
    a,s,l,b=B.m[:,:4].T
    m=np.array([1,1,0])
    p=m*np.pi/L
    use=(np.all((B.m[:,4:]==m)|(a[:,None]==np.arange(3)),axis=1))
    v=np.array([p[1],-p[0],0.])
    u=use*v[l]*np.sqrt(np.where(m[a],2.,1.)/L[a])*np.where((s==1)&(m[a]==1),-1.,1.)
    assert abs(u@u-U)<1.e-10
    z=ratio(freq(L),metal)
    Qest=k0**3/(z.real*U)
    k=k0*(1-(1+1j)/(2*Qest))
    for it in range(20):
        z=ratio(freq(L)*k/k0,metal)
        K0=B.K(k)-np.outer(u,u)/(k*k-k0*k0)
        v=np.linalg.solve(np.eye(len(u))+1j*z/k*K0,u)
        kn=np.sqrt(k0*k0-1j*z/k*(u@v))
        if abs(kn-k)<1.e-13:break
        k=kn
    err=norm(v+1j*z/k*(B.K(k)@v))/norm(v)
    assert abs(kn-k)<1.e-11 and err<1.e-7 and k.imag<0
    return dict(metal=metal,order=B.N,sigma=SIGMA[metal],Rs_ohm=ETA*ratio(freq(L),metal).real,
                skin_um=1.e6/(SIGMA[metal]*ETA*ratio(freq(L),metal).real),
                f110_GHz=freq(L),perturbative_Q=Qest,pole_GHz=k.real/k0*freq(L),
                pole_imag_GHz=k.imag/k0*freq(L),pole_Q=-.5*k.real/k.imag,relative_residual=err)

def verify():
    begin=time.perf_counter()
    pos,w,pol=fld.ports()
    L=L0;fc=freq(L);fs=fc*R
    checks=[];poles=[];conv=[]
    B=WallBasis(pos,w,pol,L,order=3)
    for f in fs[[0,5,-1]]:
        t=time.perf_counter()
        k=np.pi*f/1.49896229
        K=B.K(k)
        Ko,Ho=quadrature_K(B,k)
        C=B.C(k)
        sums=[norm(direct_trace(B,k,M)-C)/norm(C) for M in (512,4096)]
        arm=np.eye(len(K))
        checks.append(dict(GHz=f,order=B.N,trace_identity=norm(Ho-arm)/norm(arm),
                     K_quadrature=norm(K-Ko)/norm(K),Ksym=norm(K-K.T)/norm(K),
                     C_spectral512=sums[0],C_spectral4096=sums[1],wall_s=time.perf_counter()-t))
        print(checks[-1],flush=True)
        assert max(checks[-1][v] for v in ('trace_identity','K_quadrature','Ksym'))<1.e-11
        assert sums[1]<1.e-6
    fld.save_csv(TAB/'wall_identity.csv',checks)
    ref=list(dyad.operators(pos,w,pol,L,np.pi*fs/1.49896229,1.,level=1))
    old={}
    for N in (3,6,8):
        t=time.perf_counter()
        B=WallBasis(pos,w,pol,L,order=N)
        for m in SIGMA:
            poles.append(resonance(B,m))
            print(poles[-1],flush=True)
            for j,f in enumerate(fs):
                raw=B.add(ref[j].copy(),f,m)
                T0=blank(raw)
                d=old.get((m,j))
                conv.append(dict(order=N,ports=len(pos),basis=len(B.m),metal=m,GHz=f,
                                  T0_relative=norm(d-T0)/norm(T0) if d is not None else '',
                                  S0_relative=norm(fld.cal(d)-fld.cal(T0))/norm(fld.cal(T0)) if d is not None else '',
                                  min_imag_eigenvalue=np.linalg.eigvalsh(raw.imag).min(),
                                  max_sv_S=np.linalg.svd(fld.cal(T0),compute_uv=False)[0],
                                  reciprocity=norm(raw-raw.T)/norm(raw),**B.peak))
                assert conv[-1]['min_imag_eigenvalue']>=-1.e-10
                old[m,j]=T0
        conv[-1]['order_time_s']=time.perf_counter()-t
        print('order',N,conv[-1]['order_time_s'],flush=True)
    conv[-1]['verification_s']=time.perf_counter()-begin
    fld.save_csv(TAB/'wall_resonance.csv',poles)
    fld.save_csv(TAB/'wall_empty.csv',conv)

def loaded():
    """Only the archived -1 development geometry, no formal target or optimizer."""
    import objects3
    start=time.perf_counter()
    rows=[]
    x=objects3.make(-1,6,samples=5)
    args=fld.basis(6,mask=x>0)
    fs=freq(L0)*R[[0,5,-1]]
    WB={n:WallBasis(*args,order=n) for n in (6,8)}
    for f,g in zip(fs,dyad.operators(*args,np.pi*fs/1.49896229,1.,level=1)):
        for m in SIGMA:
            def solve(N):
                a=WB[N].add(g.copy(),f,m)
                t,r=fld.direct(a,x[x>0],fld.loss(f)[0])
                return t,blank(a),r
            y,y0,r=solve(6)
            v,v0,e=solve(8)
            for tag,ix in [('matched',slice(0,16)),('open',slice(16,None))]:
                d=norm((v-v0)[ix])
                rows.append(dict(material='archived_dev_minus1',n=6,GHz=f,metal=m,rows=tag,
                     raw_diff_over_scatter=norm((y-v)[ix])/d,
                     scatter_relative=norm(((y-y0)-(v-v0))[ix])/d,
                     residual6=r,residual8=e))
    rows[-1]['verification_s']=time.perf_counter()-start
    fld.save_csv(TAB/'wall_loaded.csv',rows)
    print('loaded order check',rows[-1]['verification_s'],flush=True)

if __name__=='__main__':
    for arg in sys.argv[1:] or ['verify','loaded','generate']:
        if arg=='verify':verify()
        elif arg=='loaded':loaded()
        elif arg=='generate':
            for i in range(1,7):
                if not all((OUT/(m+'_H%02d.npz'%i)).exists() for m in SIGMA):acquire(i)
            timing()
        elif arg=='timing':timing()
        else:raise SystemExit('expected verify, loaded, generate or timing')
