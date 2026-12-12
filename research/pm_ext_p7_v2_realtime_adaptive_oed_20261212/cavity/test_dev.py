"""Local checks on the existing publicly defined development geometry, no generated targets."""
from common import *
from terminal import invert
from design import material
def validation():
    m,pub,JP,_=public_grid()
    model=EmptyCalibratedModel(m,np.zeros((12,12)))
    x=material(m,-1).ravel()
    c=pub['gamma'][:24]
    idx=np.arange(24)
    s,ds=z_to_s(*model.forward(x,jac=True))
    J=transfer_jac(s,ds,c)
    rng=np.random.default_rng(10000)
    v=rng.normal(size=x.size)
    v[x<1e-3]=0;v/=np.linalg.norm(v)
    def wave(t):return load(z_to_s(model.forward(x+t*v)[0])[0],ACTIVE4,c)[0]
    ref=(realwave(wave(.0001))-realwave(wave(-.0001)))/.0002
    error=float(np.linalg.norm(ref-J@v)/np.linalg.norm(ref))
    assert error<1e-6
    print('materials FD',error,flush=True)
    sig=predict_sigma(80,t0(24))*np.ones(24)
    y=wave(0)+thermal(80,t0(24))*wave_noise(rng,24,4)
    result,details=invert(model,pub['prior'],c,y,sig)
    print(details,flush=True)
    print(result['trace'][-6:],flush=True)
if __name__=='__main__':validation()
