"""Right-Cayley calibration at N^T J N = -2J. No labels, archived fits or truth here."""
import numpy as np
from numpy.linalg import inv, norm, solve
from scipy.sparse.linalg import LinearOperator, lsmr
from scipy.linalg import lstsq
from native_array import joint_diag_eigenvectors, general_graph_sign_sync
from native_baseline import Chart


def T(x):
    return x.swapaxes(-1,-2)


def sym(x):
    return (x+T(x))/2


def J(n):
    I=np.eye(n)
    Z=np.zeros_like(I)
    return np.block([[Z,I],[-I,Z]])


def blocks(x):
    n=x.shape[-1]//2
    return x[:n,:n], x[:n,n:], x[n:,:n], x[n:,n:]


def chart_matrix(chart):
    a,k,q=chart.a, chart.k, chart.q
    c=inv(k.T)
    return np.sqrt(2.)*np.block([[a@c,a@c@q+k],[c,c@q]])


def matrix_chart(M):
    A,_,C,D=blocks(M)
    G=inv(C)
    return Chart(sym(A@G),np.sqrt(2.)*G.T,sym(G@D))


def lft(M,y):
    A,B,C,D=blocks(M)
    return (A@y+B)@inv(C@y+D)


def dual(C,s):
    """Minimal and second signed Laplacian eigenvalues, without normalization."""
    return np.linalg.eigvalsh(np.diag(s*(C@s))-C)[:2]


def synchronize(C):
    """Solve the SDP by primal/dual certificate first. ADMM if the witness fails.
    Exact discrete fallback for n<=4 or ring/path. Report SDP residual if uncertified.
    """
    n=len(C)
    scale=max(np.max(np.abs(C).sum(1)),1e-300)
    W=C/scale
    lap=np.diag(abs(W).sum(1))-W
    values,modes=np.linalg.eigh(lap)
    spectral=np.where(modes[:,0]>=0,1.,-1.)
    candidates=[spectral]
    if n<=4:
        candidates.extend(1.-2.*((i>>np.arange(n))&1) for i in range(2**(n-1)))
    else:
        # A cut ring with zero weights also admits the parity rule. Place
        # the parity correction on a zero edge or the weakest surviving link.
        z=np.arange(n)
        edges=W[z,(z+1)%n]
        assert np.count_nonzero(abs(W)>1.e-9)==2*np.count_nonzero(abs(edges)>1.e-9)
        parity=np.where(edges>=0.,1.,-1.)
        if np.prod(parity)<0: parity[np.argmin(abs(edges))]*=-1
        candidates.append(np.r_[1.,np.cumprod(parity[:-1])])
    def value(s):
        return s@(W@s)
    s=max(candidates,key=value)
    eig=dual(W,s)
    iterations=0; residual=0.; rank=1; primal=value(s)
    if eig[0]<-1e-9:
        Y=np.eye(n); Q=np.zeros_like(Y)
        for iterations in range(1,251):
            t=Y-Q+W
            vals,U=np.linalg.eigh(sym(t))
            X=(U*vals.clip(0.))@U.T
            old=Y
            Y=X+Q
            np.fill_diagonal(Y,1.)
            Q+=X-Y
            residual=max(norm(X-Y),norm(Y-old))/n
            if residual<1e-8:break
        rank=int(sum(vals>1e-6*max(vals)))
        primal=np.sum(W*X)
        alt=np.where(U[:,-1]>=0.,1.,-1.)
        if value(alt)>value(s)+1.e-10: s=alt
        eig=dual(W,s)
    s=s*s[0]
    return s,dict(admm_steps=iterations,admm_residual=residual,
        sdp_rank_est=rank,sdp_relax_minus_round_est=(primal-value(s))*scale,
        cert_min=eig[0]*scale,cert_gap=eig[1]*scale,cert_unique=int(eig[0]>=-1e-9 and eig[1]>1e-9),
        cert_psd=int(eig[0]>=-1e-9),spectral_loss=scale*(value(s)-value(spectral)),
        spectral_gap=scale*(values[1]-values[0]))


def initialize(y,w,sync='sdp'):
    """Frame reconstruction via reciprocal residues, allowing nonidentical scalar projections."""
    n=len(y[0]); eye=np.eye(n)
    b=sym(w[1:]-w[0]); g1,g2=np.trace(y[1:3],axis1=-1,axis2=-2)/n
    i1,i2=inv(b[:2])
    p=sym((i1-i2)/(1/g1-1/g2))
    t=sym(i1-p/g1)
    Bs=[p@d@inv(eye-t@d) for d in b[2:-1]]
    V=joint_diag_eigenvectors(Bs,list(y[3:-1]),n_refine=3 if len(Bs)>1 else 0)
    G=inv(V)
    L=V*np.sqrt(-np.diag(G@p@G.T))
    h=inv(L)
    obs=sym(-L.T@b[-1]@inv(eye-t@b[-1])@L)
    # Both components of each complex bridge edge are used exactly once.
    C=(obs*y[-1].conj()).real
    C[abs(y[-1])<1.e-10]=0
    np.fill_diagonal(C,0.)
    if sync=='sdp':
        s,report=synchronize(C)
    elif sync=='spectral':
        eig,U=np.linalg.eigh(np.diag(abs(C).sum(1))-C)
        s=np.where(U[:,0]>=0.,1.,-1.);s*=s[0]; report={}
    else:
        raise ValueError(sync)
    F=L*s
    k=-solve(t,F)
    q=sym(k.T@F)
    a=sym(w[0]-k@solve(q,k.T))
    return Chart(a,k,q),report,(C,s,L)


class Tangent:
    """Both derivatives are a congruence E^T H E in an orthonormal complex-symmetric basis.
    Intrinsic H=J Ω. Additive H=[[da,dk],[dk.T,-dq]]."""
    def __init__(self,point,y,mode):
        n=len(y[0]);self.n=n
        if mode=='sp':
            _,_,c,d=blocks(point)
            G=inv(c@y+d)
            self.E=np.sqrt(2.)*np.concatenate((y@G,G),axis=1)
        elif mode=='eu':
            L=inv(point.q+y)@point.k.T
            self.E=np.concatenate((np.broadcast_to(np.eye(n),L.shape),L),axis=1)
        self.i,self.j=np.triu_indices(2*n)
        self.u,self.v=np.triu_indices(n)
        self.wt=np.where(self.i==self.j,1.,np.sqrt(2.))
        self.shape=(len(y)*len(self.u),len(self.i))

    def unpack(self,x):
        H=np.empty((2*self.n,2*self.n),complex)
        H[self.i,self.j]=H[self.j,self.i]=x/self.wt
        return H

    def matvec(self,x):
        B=T(self.E)@(self.unpack(x.ravel())@self.E)
        return B[:,self.u,self.v].ravel()

    def rmatvec(self,r):
        Ebar=self.E.conj()
        M=np.zeros((len(Ebar),self.n,self.n),complex)
        M[:,self.u,self.v]=r.reshape(len(M),-1)
        H=sym((Ebar@M@T(Ebar)).sum(0))
        return H[self.i,self.j]*self.wt

    def dense(self):
        E=self.E
        b=E[:,self.i[:,None],self.u]*E[:,self.j[:,None],self.v]
        c=E[:,self.j[:,None],self.u]*E[:,self.i[:,None],self.v]
        return (T((b+c)*(.5*self.wt)[None,:,None])).reshape(self.shape)


def update(point,H,mode):
    if mode=='sp':
        omega=-J(len(H)//2)@H
        I=np.eye(len(H))
        return point@solve(I-.5*omega,I+.5*omega)
    a,k,_,q=blocks(H)
    return Chart(point.a+a,point.k+k,point.q-q)


def gn(y,w,seed,mode,outer_limit=3,inner_limit=15,point_out=False):
    n=len(y[0]); upper=np.triu_indices(n)
    p=chart_matrix(seed) if mode=='sp' else seed
    def residual(point):
        value=lft(point,y) if mode=='sp' else point.apply(y)
        return (value-w)[:,*upper].ravel()
    r=residual(p); costs=[norm(r)]
    stop='cap'; tests=0; niter=0; itcond=np.nan
    for step in range(outer_limit if n>4 else 18):
        jac=Tangent(p,y,mode)
        if n>4:
            op=LinearOperator(jac.shape,jac.matvec,jac.rmatvec,dtype=complex)
            ans=lsmr(op,-r,maxiter=inner_limit,atol=1.e-8,btol=1.e-8)
            h=ans[0];niter+=ans[2];itcond=ans[6]
        else:
            h=lstsq(jac.dense(),-r,lapack_driver='gelsy')[0]
        H=jac.unpack(h)
        if norm(h)<1.e-11:
            stop='step';break
        for k in range(10):
            tests+=1
            try:
                trial=update(p,H*(.5**k),mode)
                d=residual(trial)
            except np.linalg.LinAlgError:
                continue
            c=norm(d)
            if np.isfinite(c) and c<costs[-1]:
                p=trial;r=d;costs.append(c);break
        else:
            stop='no_decrease';break
        if costs[-2]-costs[-1]<1.e-10*costs[-2]:
            stop='cost';break
    M=p if mode=='sp' or point_out else chart_matrix(p)
    return M,dict(stop=stop,gn_steps=len(costs)-1,attempts=tests,lsmr_iters=niter,
                  lsmr_condition=itcond,initial_fit=costs[0],end_fit=costs[-1]),np.asarray(costs)
