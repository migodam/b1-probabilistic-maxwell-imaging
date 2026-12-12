"""Identical outer and physical selection rules, at four active ports per code."""
from coded_model import *
from fit import Job,sq
from formal import CASES
class CodedJob(Job):
    def __init__(self,packet,method,budget,cycle):
        self.fit_type=lambda data:CodedFit(data,cycle)
        super().__init__(packet,method,budget)
        self.i=(na*np.arange(nc)[:,None]+ai).ravel()
        self.j=np.tile(aj,nc)
    def audit_loss(self,x):
        C,a=self.op.raw(x,6,True)
        return sq(upper(C)-self.op.obs)/self.denom,a
    def observations(self,x,h,count):
        obs=shift(self.O[:count],h).reshape(count,-1,na)
        blank=self.op.calc(x*0,count,h)
        scale=1./np.sqrt(max(sq((blank-obs)[:,self.i,self.j]),1e-16))
        return obs,scale,np.full(count*len(self.i),scale)
def main(root=BASE/'coded'):
    for k,name in enumerate(CASES):
        for protocol in (['Fixed','Cycle'] if k%2==0 else ['Cycle','Fixed']):
            dest=root/protocol/'fits'
            cycle=protocol=='Cycle'
            methods=['Port','Bare'] if (k+int(cycle))%2==0 else ['Bare','Port']
            for method in methods:
                if (dest/(name+'_'+method+'.npz')).exists():continue
                j=CodedJob(root/protocol/'24/legal'/(name+'.npz'),method,90.,cycle)
                ds=[2.55,1.,.65,.27,.09,H0] if method=='Port' else [H0]*6
                j.solve(list(zip(ds,[1,2,3,5,6,6],[30]*5+[60])),.01)
                print(protocol,end=' ')
                j.finish(dest/(name+'_'+method))
if __name__=='__main__':main()
