"""Two prespecified additional mesh sensitivities. Does not supply training data."""
from collect import *
from meshdev import TRAIN
def sample(i):
    p=metadata(i)['peak']
    acquire(ROOT/'fine20'/('i%d_q300_e%d.npz'%(i,p)),i,n=20,samples=4,f=TRAIN)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as ex:list(ex.map(sample,[7,9]))
    bundle('fine20')

