"""Optional analytic clipping for two isotropic balls. Nonoverlapping caps only."""
from solid import *
from scipy.special import j0,j1
t1,w1=np.polynomial.legendre.leggauss(12)
class Clipped(Fourier):
    def __init__(self,op,n=0):
        super().__init__(op,n)
        self.pair='cut'
    def raw(self,family,z):
        if family!='pair':return super().raw(family,z)
        values=np.zeros((len(self.op.used),10))
        for k in (0,4):
            center=z[k:k+3];radius=z[k+3];amp=z[-1]
            p=self.element('ball',np.r_[center,(radius*np.eye(3)).ravel(),amp])
            values[:,0]+=p[:,0]
            values[:,k+1:k+4]+=p[:,1:4]
            values[:,k+4]+=p[:,4]+p[:,8]+p[:,12]
            values[:,9]+=p[:,13]
            for axis,c in enumerate(center):
                a=.5-abs(c)
                if a>=radius:continue
                # Cap along outward-facing coordinate s, from s=a to s=radius.
                f=self.freq
                sa=np.sign(c)
                par=sa*f[:,axis]
                tang=norm(np.delete(f,axis,axis=1),axis=1)
                x=(radius+a+(radius-a)*t1)/2
                wg=w1*(radius-a)/2
                q=radius**2-x*x
                def disk(q):
                    arg=tang[:,None]*np.sqrt(q)
                    v=2*np.pi*q*np.where(arg<1.e-6,.5-(arg*arg)/16,j1(arg)/np.maximum(arg,1.e-12))
                    return arg,v
                omega,area=disk(q)
                phase=self.phase+f@center
                phi=phase[:,None]+np.outer(par,x)
                cos=np.cos(phi)
                scalar=(cos*area)@wg
                g=-((np.sin(phi)*area)@wg)[:,None]*f
                g[:,axis]+=sa*np.cos(phase+par*a)*disk(radius*radius-a*a)[1].ravel()
                dr=(cos*j0(omega))@(2*np.pi*radius*wg)
                v=np.column_stack((amp*scalar,amp*g,amp*dr,scalar))
                v=v.reshape(-1,4,6).mean(1)*np.asarray(self.factor).reshape(-1,1)
                values[:,0]-=v[:,0]
                values[:,k+1:k+5]-=v[:,1:5]
                values[:,9]-=v[:,5]
        w=limits(z)
        return values[:,0],values[:,1:],w,limit_jac(z)

def limits(z):
    c=np.array([z[:3],z[4:7]])
    r=z[[3,7]]
    dist=np.sort(.5-abs(c),axis=1)
    return np.r_[r-dist[:,0]-.06,r-norm(dist[:,:2],axis=1),r.sum()-norm(c[1]-c[0])]
def limit_jac(z):
    step=1.e-6
    return np.stack([(limits(z+e)-limits(z-e))/(2*step) for e in np.eye(len(z))*step],axis=1)
def clip_seed(u):
    x=u.copy()
    for _ in range(4):
        for i in [0,4]:
            dist=np.sort(.5-abs(x[i:i+3]))
            x[i+3]=min(x[i+3],dist[0]+.0599,norm(dist[:2])-.0001)
        excess=x[3]+x[7]+.0001-norm(x[:3]-x[4:7])
        if excess>0:x[[3,7]]-=excess/2
    return x
def test():
    rng=np.random.default_rng(337)
    op=Cosine();ft=Clipped(op,32)
    rows=[]
    for i in range(3):
        v=np.roll([.295,.021,.003],i)
        z=np.r_[v,.23,-v,.236,6.1]
        dz=rng.normal(size=z.size)
        a,J,_,_=ft.raw('pair',z)
        b=1.e-6
        d1=J@dz
        d2=(ft.raw('pair',z+b*dz)[0]-ft.raw('pair',z-b*dz)[0])/(2*b)
        rel=norm(d2-d1)/norm(d1)
        mass=sum(4*np.pi*r**3/3-np.pi*(r-.205)**2*(r-(r-.205)/3) for r in z[[3,7]])*z[-1]
        diff=abs(a[0]-mass)/mass
        assert rel<1.e-7 and diff<1e-12
        print('cap',i,rel,diff)
        rows.append(dict(axis=i,relative=rel,mass_error=diff))
    save_csv(ROOT/'cap_check.csv',rows)
if __name__=='__main__':test()
