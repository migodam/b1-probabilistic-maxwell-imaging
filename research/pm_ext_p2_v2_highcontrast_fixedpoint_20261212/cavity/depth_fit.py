"""Unmodified Port/Bare/CIE and soft-wave schedules in a larger modal section."""
from order import Job,OrderJob,BASE,Fit,N,basis,aggregate,H0,np
ROOT=BASE/'depth'
ARMS=['Bare','Port','CIE','Soft']
def changed(obs,k=70):
    op=Fit(obs)
    phi,op.lam=basis(2*N,(k-26)//2)
    op.basis=aggregate(phi,N)
    op.v=op.basis.reshape(N**3,-1)
    op.k=len(op.lam)
    assert op.k==k
    return op
class DepthJob(Job):
    fit_type=staticmethod(changed)
    extension=OrderJob.extension
    def __init__(self,p,method):
        super().__init__(p,method,90.)
        if method=='Soft':self.soft_state=self.extension
        self.scales={}
def main():
    packets=sorted((ROOT/'n32_k70/legal').glob('*.npz'))
    assert len(packets)==3
    for k,packet in enumerate(packets):
        for method in np.roll(ARMS,k).tolist():
            dest=ROOT/'fits'/(packet.stem+'_'+method)
            if dest.with_suffix('.npz').exists():continue
            job=DepthJob(packet,method)
            if method=='CIE':job.solve([(H0,6,105)]*2,.01)
            else:
                h=[2.55,1.,.65,.27,.09,H0] if method=='Port' else [H0]*6
                job.solve(list(zip(h,[1,2,3,5,6,6],[30]*5+[60])),.01)
            job.finish(dest)
if __name__=='__main__':main()
