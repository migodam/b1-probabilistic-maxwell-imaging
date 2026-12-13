"""Independent fine-grid check for the four development objects."""
from collect import *
TRAIN=fc*np.array([.997,1.022,1.067,1.10,1.185,1.246,1.318])
if __name__=='__main__':
    for idx in (-1,-4,-2,-3):
        acquire(ROOT/'meshdev'/('d%d.npz'%(-idx)),idx,n=16,samples=5,f=TRAIN)
        bundle('meshdev')
