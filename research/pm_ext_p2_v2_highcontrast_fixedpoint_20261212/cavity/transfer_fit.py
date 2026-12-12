"""Six fixed paths on the same legal 24 x 10 amplitudes for unseen materials."""
from cover_fit import Local,Global,BASE,H0,np
from order import OrderJob
ARMS=['Raw','Local','Decode','Global','CIE','Soft']
def main():
    root=BASE/'transfer/Cover'
    packets=sorted((root/'24/legal').glob('random*.npz'))
    assert len(packets)==18
    for k,packet in enumerate(packets):
        for method in np.roll(ARMS,k).tolist():
            dest=root/'fits'/(packet.stem+'_'+method)
            if dest.with_suffix('.npz').exists():continue
            j=(Local if method in ('Raw','Local') else Global)(packet,method)
            if method=='Soft':
                j.soft_state=OrderJob.extension.__get__(j)
                j.scales={}
            if method=='CIE':j.solve([(H0,6,105)]*2,.01)
            else:
                h=[2.55,1.,.65,.27,.09,H0] if method in ('Global','Local') else [H0]*6
                j.solve(list(zip(h,[1,2,3,5,6,6],[30]*5+[60])),.01)
            j.finish(dest)
if __name__=='__main__':main()
