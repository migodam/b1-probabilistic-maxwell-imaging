"""Measure the physical device first. Empty-only calibration is additive in S."""
from design import *
from specimens import SEED,phases
from cases import *
from time import perf_counter
from numpy.linalg import norm
def ref(L,f):
    set_box(L)
    pos,w,p=fld.ports()
    return np.array([fld.match(r)[2][:,:16] for r in fld.dyad.operators(pos,w,p,L,np.pi*f/1.49896229,1+1j/300)])
def shift(Z,deg):
    if not deg:return Z.copy()
    P=np.exp(1j*phases(deg))
    out=Z*(P[:,None]*P[None,:16])
    out[:,:16]+=fld.ZERO/fld.GAIN*np.diag(P[:16]**2-1.)
    return out
def make(tag):
    if all(obs(key).exists() for key in cases(tag)):return
    g=pool(tag)
    start=perf_counter()
    L=L1 if tag=='long' else L0
    f=freq(L)*R
    nom=ref(L,f)
    deg={'phase1':1,'phase2':2,'phase5':5,'combo':5}.get(tag,0)
    train={}
    for i in range(1,7):
        seed=SEED[g]+i+100000000
        with np.load(source(tag,i)) as z:
            np.testing.assert_allclose(z['f'],f,rtol=1.e-11,atol=1.e-12)
            T=shift(z['T'],deg);B=shift(z['T0'],deg)
        assert B.shape==T.shape==(11,18,16) and np.isfinite(T+B).all()
        h={}
        for b,j in IX.items():
            a=j[:-1]
            S=fld.cal(T[a]);Z=fld.cal(B[a])
            U=fld.noise(S,Z,60.,seed)
            assert abs(norm(U-S)/norm(S-Z)-.001)<1.e-12
            h[b+'S']=U
            h[b+'H1']=fld.noise(T[a,16:],B[a,16:],60,seed+313)
            h[b+'H2']=fld.noise(T[-1,:16],B[-1,:16],60,seed+626)
            for mode in modes(tag):
                train[b,mode,i]=U-Z+fld.cal(nom[a]) if mode=='cal' else U
        save(offline(tag,i),T=T,T0=B,nom=nom,seed=seed,f=f,deg=deg,**h)
    for key in cases(tag):
        _,b,c,r=key.split('_');lo=1+3*int(r)
        save(obs(key),S=[train[b,c,i] for i in range(lo,lo+3)],f=f[IX[b][:-1]],snr=[60.]*3,q=300)
    elapsed=perf_counter()-start
    (FOLD/'offline'/(tag+'_packet.txt')).write_text(str(elapsed))
    print(tag,len(list(cases(tag))),elapsed,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:] or TAGS:make(tag)
