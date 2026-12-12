"""A common-reference network transform and a resolution of AG(2,4)."""
from coded_model import *
def design():
    # Numbers 0,1,a,a+1 over GF(2) with a^2=a+1.
    def mul(x,y):
        z=(x if y&1 else 0) ^ ((x<<1) if y&2 else 0)
        return (z^7) if z&4 else z
    vertical=[[4*x+y for y in range(4)] for x in range(4)]
    lines=[[4*x+(mul(s,x)^b) for x in range(4)] for s in range(4) for b in range(4)]
    active=np.array(vertical+lines+vertical)
    E=np.eye(M)[active].sum(axis=1)
    assert np.array_equal(E[:20].T@E[:20],np.ones((M,M))+4*np.eye(M))
    return active
class Cover(Codes):
    def __init__(self,cycle=False):
        self.active=design()
        self.B=np.eye(M)[self.active].swapaxes(1,2)
        options=np.unique(gamma)
        self.refl=options[abs(1-S0*options).argmax()]
        self.g=(1-self.B.sum(axis=2))*self.refl
        self.count=self.B.sum(axis=2).T@self.B.sum(axis=2)
    def decode(self,obs):
        # Input contains just the ten measured ordered upper elements in each time slot.
        a=np.zeros(obs.shape[:2]+(na,na),complex)
        a[:,:,ai,aj]=obs;a[:,:,aj,ai]=obs
        common=solve(np.eye(na)-self.refl*a,a)
        packed=(self.B@common@self.B.swapaxes(1,2)).sum(axis=1)/self.count
        s=solve(np.eye(M)+self.refl*packed,packed)
        return sym(O@s@O.T)
def check():
    c=Cover()
    rng=np.random.default_rng(2345)
    for dist in [.35,.99]:
        r=rng.normal(size=(6,M,M))+1j*rng.normal(size=(6,M,M))
        r=sym(r);r*=dist/np.linalg.norm(r,2,axis=(1,2))[:,None,None]
        obs=c.observe(r,np.repeat(np.eye(M)[None],len(r),axis=0))[0]
        err=norm(c.decode(upper(obs))-r)/norm(r)
        print('cover',dist,err,c.refl)
        assert err<1e-11
if __name__=='__main__':check()
