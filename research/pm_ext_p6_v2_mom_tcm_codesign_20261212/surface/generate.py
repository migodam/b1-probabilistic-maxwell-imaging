"""Offline synthetic acquisition only. This module is never imported by fit."""
from common import *
from pmchwt import Layers

def generate():
    if any(LEGAL.glob('*.npz')):
        raise FileExistsError('Existing acquisition. Use the provided records or an empty replay directory.')
    t=Cost()
    rng=np.random.default_rng(6122613)
    m=Metal((14,2))
    families=np.r_[np.arange(4),rng.integers(0,4,size=2)]
    rng.shuffle(families)
    rows=[]
    for name,j in zip(IDS,families):
        start=Cost()
        p=library()[9*j+rng.integers(0,9)].copy()
        p[1]+=rng.uniform(-.002,.002)
        p[2:5]+=rng.uniform(-.0018,.0018,3)
        p[5:8]+=rng.uniform(-.10,.10,3)
        eps=rng.uniform(2.,4.6)-.04j
        layers=Layers(p,8,16)
        op=layers.couple(p,m)
        z,state,res=op.solve(eps,details=True)
        raw=op.solve(eps,sym=False)
        zero=op.solve(1.)
        nofeedback=op.solve(eps,feedback=False)
        assert res<1e-8 and validate(z)['smax']<1.0000001
        assert np.max(abs(p[2:5]+p[1]*layers.x))<.12
        noise=lambda n: SIGMA*(rng.normal(size=n)+1j*rng.normal(size=n))
        y=train(z)+noise(200)
        yb=held(z)+noise(36)
        a=layers.system(p,eps,False)
        np.savez_compressed(OFFLINE/(name+'.npz'),z=z,p=p,eps=eps,state=state,raw_z=raw,no_feedback=nofeedback,
                            zero_z=zero,clean=train(z),clean_held=held(z),noisy_held=yb,
                            residual=res,raw_matrix_sym=REL(a,a.T))
        np.savez_compressed(LEGAL/(name+'.npz'),y=y,sigma=SIGMA,z0=m.z0)
        rows.append(dict(id=name,train='legal/'+name+'.npz',score='offline/'+name+'.npz',**start.read()))
        print('acquired',name,round(rows[-1]['wall_s'],3),flush=True)
    table(DATA/'observations.csv',rows)
    dump(DATA/'acquisition.json',dict(**t.read(),metal=m.info))


if __name__=='__main__': generate()
