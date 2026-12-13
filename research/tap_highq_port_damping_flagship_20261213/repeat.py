from collect import *
from meshdev import TRAIN
if __name__=='__main__':
    for i in range(1,13):
        p=metadata(i)['peak']
        acquire(ROOT/'repeat'/('i%d_q300_e%d.npz'%(i,p)),i,n=12,samples=5,f=TRAIN)
    bundle('repeat')

