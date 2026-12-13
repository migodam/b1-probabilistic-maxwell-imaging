"""Explicit readout replay. Timed separately because opening the frozen S8 arrays and reloading circuits was not timed in the original export."""
from common import *
def main(name):
    legal=load(LEGAL/(name+'.npz'))
    hidden=load(OFFLINE/(name+'_held.npz'))
    source=load(HERE/'input'/'stars.npz')
    l,ix,w=settings(name)
    sigma=SIGMA/np.sqrt(np.repeat(w,10))
    timer=Cost()
    y=[];h=[]
    for j,key in enumerate(IDS):
        z=load(OFFLINE/(name+'_'+key+'.npz'))['z']
        y.append(train(z,name)+sigma*source['direction'][j])
        h.append(held(z)+SIGMA*source['held'][j])
    info=timer.read()
    err=max(np.max(abs(y-legal['y'])),np.max(abs(h-hidden['noisy'])))
    assert err<1e-11
    dump(DATA/(name+'_readout_replay.json'),dict(error=err,**info))
if __name__=='__main__':
    for a in ('S1','S2'):main(a)
