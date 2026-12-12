"""The identical 24-by-10 training packet is passed to each of the four arms."""
from cover import *
from coded_fit import CodedJob,Job,sq,CASES
class Local(CodedJob):
    def __init__(self,p,method):
        super().__init__(p,method,90.,False)
        self.op.codes=Cover()
        self.base=self.op.physical(self.x0*0)
        self.denom=sq(self.base-self.op.obs)
class Global(Job):
    def setup(self,data):
        self.codes=Cover()
        self.raw=data
        return Fit(self.codes.decode(data))
    def __init__(self,p,method):
        self.fit_type=self.setup
        super().__init__(p,method,90.)
        v=measure(FREQ[:-1],self.op.lam,np.zeros((self.op.k,)*2))
        self.denom=sq(upper(self.codes.observe(v[0],v[1])[0])-self.raw)
    def audit_loss(self,x):
        v=(x@self.op.v).reshape(self.op.k,self.op.k)
        T,F,a=evaluate(FREQ[:-1],self.op.lam,v,check=True)
        S=S0*np.eye(M)+GAIN*T
        active,_,err=self.codes.observe(S,F)
        assert err<1e-8
        a['residual']=max(a['residual'],err)
        return sq(upper(active)-self.raw)/self.denom,a
def main():
    root=BASE/'cover/Cover'
    for k,name in enumerate(CASES):
        packet=root/'24/legal'/(name+'.npz')
        for method in np.roll(['Global','Raw','Decode','Local'],k).tolist():
            dest=root/'fits'/(name+'_'+method)
            if dest.with_suffix('.npz').exists():continue
            j=(Global if method in ('Global','Decode') else Local)(packet,method)
            h=[2.55,1.,.65,.27,.09,H0] if method in ('Local','Global') else [H0]*6
            j.solve(list(zip(h,[1,2,3,5,6,6],[30]*5+[60])),.01)
            j.finish(dest)
if __name__=='__main__':main()
