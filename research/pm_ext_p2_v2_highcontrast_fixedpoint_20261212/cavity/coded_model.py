"""Four-port feedback in a coded readout. No full network is inferred from the data."""
from model import *
O=np.linalg.qr(np.random.default_rng(84391).normal(size=(M,M)))[0]
gamma=np.load(HERE/'codebook.npz')['gamma']
nc=len(gamma);na=4
ai,aj=np.triu_indices(na)
def upper(a):return a[...,ai,aj]
class Codes:
    def __init__(self,cycle):
        active=np.array([0,4,8,12])[None,:]+(np.arange(nc)[:,None]%4)*int(cycle)
        self.active=active
        self.B=np.eye(M)[active].swapaxes(1,2)
        self.g=np.zeros((nc,M),complex)
        for k,a in enumerate(active):
            self.g[k,np.setdiff1d(np.arange(M),a)]=gamma[k]
    def observe(self,S,W):
        s=O.T@S@O
        src=O@self.B
        lhs=np.eye(M)-self.g[None,:,:,None]*s[:,None,:,:]
        U=solve(lhs,np.broadcast_to(self.B,(len(S),nc,M,na)))
        D=(self.B.transpose(0,2,1)@s[:,None])@U
        incident=O@U
        return D,W[:,None]@incident,norm(lhs@U-self.B,axis=2).max()
    def physical(self,S,H):
        return self.observe(S,H)
    def direct(self,lam,V,h):
        # Independent full modal solve using the admittance seen from every passive port.
        y=(1-self.g)/(1+self.g)
        hh=W**2*y/(1+R*y)
        hh[abs(self.g)<1e-14]=h
        C=(O*hh[:,None,:])@O.T
        A,_=matrices(FREQ,lam,V,0.)
        A=np.tile(A[:,None],(1,nc,1,1))
        A[:,:,:M,:M]-=1j*C
        rhs=np.zeros(A.shape[:3]+(na,),complex);rhs[:,:,:M]=O@self.B
        J=solve(A,rhs)
        T=rhs.swapaxes(-1,-2)@J
        probes=np.random.default_rng(98807).normal(size=(2,20))
        probes=probes/norm(probes,axis=1)[:,None]
        return T,-2j*W**2/(1+R)*probes@J[:,:,:20],norm(A@J-rhs,axis=-2).max()
def shift(T,h):
    return solve(np.eye(na)-1j*(h-H0)*T,T)
class CodedFit(Fit):
    def __init__(self,obs,cycle):
        super().__init__(np.zeros((len(obs),M,M)))
        self.codes=Codes(cycle)
        self.obs=obs
        z=np.empty(obs.shape[:2]+(na,na),complex)
        z[:,:,ai,aj]=obs;z[:,:,aj,ai]=obs
        self.true=(z-S0*np.eye(na))/GAIN
    def physical(self,x):
        return upper(S0*np.eye(na)+GAIN*self.raw(x,len(self.obs))[0])
    def raw(self,x,count,check=False):
        v=(x@self.v).reshape(self.k,self.k)
        out=evaluate(FREQ[:count],self.lam,v,H0,check=check)
        t,u=out[:2]
        S=S0*np.eye(M)+GAIN*t
        C,F,res=self.codes.observe(S,u)
        if check:
            cert=out[2]
            cert['residual']=max(cert['residual'],res)
            assert cert['residual']<1e-8
            return C,cert
        return (C-S0*np.eye(na))/GAIN,F
    def calc(self,x,count,h,deriv=False):
        t,F=self.raw(x,count)
        D=np.linalg.inv(np.eye(na)-1j*(h-H0)*t)
        T=(t@D).reshape(count,-1,na)
        if not deriv:return T
        G=(F@D).swapaxes(2,3).reshape(-1,na,self.k)
        alpha=np.repeat(1+.002j*3/FREQ[:count],nc)
        U=G[:,ai,:,None]*G[:,aj,None,:]*alpha[:,None,None,None]
        U=U.reshape(count*nc*len(ai),-1)
        return T,U.real@self.v.T+1j*(U.imag@self.v.T)
def small():
    rng=np.random.default_rng(47)
    x=rng.random(N**3)*5
    d=rng.normal(size=len(x))
    for cycle in (False,True):
        op=CodedFit(np.tile(upper(np.eye(4)),(7,24,1)),cycle)
        for h in (H0,.07,2.55):
            T,J=op.calc(x,7,h,True)
            v=(x@op.v).reshape(op.k,op.k)
            L,z,r=op.codes.direct(op.lam,v,h)
            e=norm(L-T.reshape(L.shape))/norm(L)
            S,H,_=measure(FREQ,op.lam,v)
            if h==H0:
                _,pred,_=op.codes.physical(S,H)
                assert norm(pred-z)/norm(z)<1e-11
            eps=1e-6
            deriv=(op.calc(x+eps*d,7,h)-op.calc(x-eps*d,7,h))/(2*eps)
            delta=upper(deriv.reshape(L.shape)).ravel()
            ed=norm(J@d-delta)/norm(delta)
            print('cycle, h, circuit, column residual, derivative',cycle,h,e,r,ed)
            assert ed<1e-6 and max(r,e)<1e-10
if __name__=='__main__':small()
