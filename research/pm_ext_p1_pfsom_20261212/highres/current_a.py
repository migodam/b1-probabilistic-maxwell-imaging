"""Port feedback, sourcewise SOM and FFT-TSOM, normalized to incident power waves."""
import numpy as np
from scipy.fft import fftn,ifftn
from scipy.linalg import svd
from contract import ACTIVE, ACTIVE_UPPER, load_transfer, take_upper
from network import passive_indices

TAU=.01
N=12
M=N**3*3
PASSIVE=passive_indices(16,ACTIVE)
MASK=np.triu(np.ones((4,4),bool))
FREQ=(np.abs(np.fft.fftfreq(N)*N)<=2)
BAND=FREQ[:,None,None]&FREQ[None,:,None]&FREQ[None,None,:]

def scaled_cols(j):
    return np.linalg.norm(j,axis=0)

def lowpass(j):
    shape=j.shape
    fields=j.T.reshape((-1,3,N,N,N))
    q=fftn(fields,axes=(-3,-2,-1),norm='ortho')
    q*=BAND
    return ifftn(q,axes=(-3,-2,-1),norm='ortho').reshape(shape[::-1]).T

def power_basis(f):
    # f.port_factor contains the dipole normalization and the source cell volume.
    b=f._B128_t.T
    bw=2*b@f._P
    cw=f.port_factor*(f._P@b.T)
    order=np.r_[ACTIVE,PASSIVE]
    q,r=np.linalg.qr(cw[order].conj().T)
    assert np.min(abs(np.diag(r)))>1.e-10*abs(r[0,0])
    return b,bw,cw,q

def physical_current(f,x,cache):
    j=(f.alpha*x*cache['fields'].reshape(16,3,-1)).reshape(16,-1).T
    return j @ (2*np.linalg.solve(np.eye(16)+cache['impedance'],np.eye(16)))

def loaded_tangent(cq,W):
    wt=W.transpose(0,2,1)
    h=wt@cq
    a,b=ACTIVE_UPPER
    return (.5*(h[:,a,:,None]*wt[:,b,None,:]+h[:,b,:,None]*wt[:,a,None,:])).reshape(-1,cq.shape[1]*16)

def flatnorm(a):
    return np.vdot(a,a).real

class Band:
    def __init__(self,f,x0,cache,y,gamma,method):
        self.f,self.s0,self.gamma,self.method=f,f.background_S,gamma,method
        self.common=method=='pf'
        self.ts=method=='tsom'
        self.b,self.bw,self.c,self.q=power_basis(f)
        self.qh=self.q.conj().T
        self.cq=self.c@self.q
        self.trace=[]
        self.ratio=None
        self.y=np.where(MASK,y,0.)
        self.j=physical_current(f,x0,cache)
        if self.common:
            self.inc=self.bw
        else:
            w0=load_transfer(self.s0,ACTIVE,gamma)
            self.w0=w0
            self.inc=self.expand(self.bw,w0)
            self.t=np.linalg.solve(np.eye(12)-gamma[:,:,None]*self.s0[np.ix_(PASSIVE,PASSIVE)],
                                   np.eye(12)*gamma[:,:,None])
            self.j=self.expand(self.j,load_transfer(np.eye(16)-2*np.linalg.inv(np.eye(16)+cache['impedance']),
                                                    ACTIVE,gamma))
            # For each code use W^T C. All rows are in span(Q^H).
            self.rx=w0.transpose(0,2,1)@self.cq
            self.data=np.where(MASK,self.y-self.s0[ACTIVE]@w0,0.)
            weights=0.
            anchor=np.zeros((16,96),complex)
            self.proj=np.zeros((96,16,16),complex)
            self.ranks=[]
            for k in range(24):
                for tx in range(4):
                    ids=slice(0,tx+1)
                    d=self.rx[k,ids]
                    u,s,vh=svd(d,full_matrices=False,check_finite=False)
                    rank=np.count_nonzero(s>=TAU*s[0])
                    self.ranks.append(rank)
                    v=vh[:rank].conj().T
                    col=k*4+tx
                    anchor[:,col]=v@((u[:,:rank].conj().T@self.data[k,ids,tx])/s[:rank])
                    self.proj[col]=v@v.conj().T
                    weights+=flatnorm(d)
            self.ratio=240/weights
            self.anchor=anchor
            self.j=self.q@anchor+self.project(lowpass(self.j) if self.ts else self.j)
            self.linear=self.observe(self.j)-self.data

    @staticmethod
    def expand(m,w):
        return m@w.transpose(1,0,2).reshape(16,-1)

    def green(self,j):
        # complex64 convolution, complex128 ports, as in the parent's state solver.
        a=np.ascontiguousarray(j.T.reshape((-1,3,N,N,N)),dtype=np.complex64)
        out=np.empty_like(a)
        for start in range(0,len(a),16):
            sl=slice(start,start+16)
            out[sl]=self.f._apply_green(a[sl])
        cj=self.c@j
        result=out.reshape(len(a),-1).T-self.b@cj
        if not self.common:
            a=cj[PASSIVE].reshape(12,24,4).transpose(1,0,2)
            result+=self.bw[:,PASSIVE]@(self.t@a).transpose(1,0,2).reshape(12,-1)
        return result

    def refresh(self):
        cj=self.c@self.j
        s=self.s0+.5*(cj+cj.T)
        w=load_transfer(s,ACTIVE,self.gamma)
        r=take_upper(s[ACTIVE]@w-self.y)
        L=loaded_tangent(self.cq,w)
        u,sp,vh=svd(L,full_matrices=False,check_finite=False)
        keep=sp>=TAU*sp[0]
        self.v=vh[keep].conj().T
        self.vh=vh[keep]
        step=-self.v@((u[:,keep].conj().T@r)/sp[keep])
        self.j+=self.q@step.reshape(16,16)
        self.linear=r+L@step
        self.L=L
        if self.ratio is None:
            self.ratio=240/flatnorm(L)
            self.initial_spectrum=sp
        self.rank=int(keep.sum())
        self.bshare=flatnorm(self.v[4*16:])/self.rank

    def observe(self,j):
        a=self.qh@j
        if self.common:
            return self.L@a.ravel()
        return np.where(MASK,self.rx@a.reshape(16,24,4).transpose(1,0,2),0.)

    def back(self,v):
        if self.common:
            return self.q@(self.L.conj().T@v).reshape(16,16)
        a=self.rx.conj().transpose(0,2,1)@np.where(MASK,v,0.)
        return self.q@a.transpose(1,0,2).reshape(16,-1)

    def dominant(self,j):
        h=self.qh@j
        if self.common:
            return (self.v@(self.vh@h.ravel())).reshape(16,16)
        return (self.proj@h.T[:,:,None])[:,:,0].T

    def project(self,j):
        return j-self.q@self.dominant(j)

    def line_inner(self,r,t,y,z):
        if self.common:
            return np.vdot(r,t).real+self.ratio*np.vdot(y,z).real
        return (np.sum((r.conj()*t).real,axis=0)
                +self.ratio*np.sum((y.conj()*z).real,axis=1).ravel())

    def update(self,x,it):
        if self.common and (it-1)%4==0:
            self.refresh()
        chi=np.tile(self.f.alpha*x,3)[:,None]
        field=self.inc+self.green(self.j)
        r=self.j-chi*field
        grad=r-self.green(chi*r.conj()).conj()+self.ratio*self.back(self.linear)
        p=-self.project(grad)
        if self.ts:
            p=self.project(lowpass(p))
        leakage=np.linalg.norm(self.dominant(p))/max(np.linalg.norm(p),1.e-30)
        assert leakage<1.e-6
        dp,gp=self.observe(p),self.green(p)
        ap=p-chi*gp
        alpha=-self.line_inner(r,ap,self.linear,dp)/np.maximum(self.line_inner(ap,ap,dp,dp),1.e-60)
        before=flatnorm(r)+self.ratio*flatnorm(self.linear)
        self.j+=p*alpha
        field+=gp*alpha
        self.linear+=dp*(alpha if self.common else alpha.reshape(24,1,4))
        after=flatnorm(self.j-chi*field)+self.ratio*flatnorm(self.linear)
        if not np.isfinite(after) or after>before*(1+2.e-5)+1.e-12:
            raise ArithmeticError('auxiliary line search failed')
        self.trace.append([it,self.rank if self.common else sum(self.ranks),
                           self.bshare if self.common else 0.,leakage,before,after])
        a=self.f.alpha*field
        num=(a.conj()*self.j).real.reshape(3,N**3,-1).sum(axis=(0,2))
        den=(a.real**2+a.imag**2).reshape(3,N**3,-1).sum(axis=(0,2))
        return num/self.ratio,den/self.ratio

def box_ls(num,den,pen):
    # Jacobi is contractive because the state diagonal is positive and pen
    # has the strictly diagonally dominant Neumann graph form.
    diag=den+pen.diagonal()
    x=np.clip(num/diag,0.,5.5)
    for _ in range(100):
        new=np.clip(x+(num-den*x-pen@x)/diag,0.,5.5)
        if max(abs(x-new))<1.e-10:
            return new
        x=new
    raise ArithmeticError('material fixed point has not converged')

def optimize(trial):
    trial.stage='build_subspaces'
    bands=[Band(f,trial.x0,trial.cache[i],trial.wave[i],trial.gamma[i],trial.method)
           for i,f in enumerate(trial.models)]
    x=trial.x0
    pen=(trial.reg.T@trial.reg).tocsr()*trial.sigma**2
    try:
        for it in range(1,241):
            num,den=np.zeros_like(x),np.zeros_like(x)
            for l,band in enumerate(bands):
                trial.stage=f'current_{it}_band_{l+1}'
                trial.check()
                b,d=band.update(x,it)
                num+=b
                den+=d
            x=box_ls(num,den,pen)
            if it==1 or not it%4:
                trial.audit(x,it)
        return 'readout_limit'
    finally:
        for l,o in enumerate(bands):
            trial.extra[f'current_{l}']=np.array(o.trace)
            if hasattr(o,'initial_spectrum'):
                trial.extra[f'spectrum_{l}']=o.initial_spectrum
