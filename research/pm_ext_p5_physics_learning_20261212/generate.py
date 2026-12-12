"""Independent random 3-D materials, no test files other than the apparatus design."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation
import argparse

def phantom(rng):
    grid=np.stack(np.meshgrid(*([np.arange(N)+.5-N/2]*3),indexing='ij'),axis=-1)
    materials=np.zeros(grid.shape[:-1])
    for _ in range(rng.integers(2,6)):
        c=rng.uniform(-2.75,2.75,3)
        axes=rng.uniform(1.15,3.15,3)
        R=Rotation.random(random_state=rng).as_matrix()
        rho=np.linalg.norm((grid-c)@R/axes,axis=-1)
        contrast=rng.uniform(.45,2.7)*np.clip((1.-rho)*axes.min()+.5,0,1)
        materials=np.maximum(materials,contrast)
    return materials.ravel()

def generate(i):
    path=ART/'training'/f'{i:03d}.npz'
    if path.is_file(): return
    t0,p0=wall(),cpu()
    rng=np.random.default_rng(SEED+i)
    x=phantom(rng)
    snr=SNRS[i%2]
    sigma=acquisition_times(snr)['coded']['thermal_sigma']
    gamma,_=design()
    states,errs=[],[]
    for f,g in zip(fixtures(N),gamma):
        s,_,_,err=f.evaluate(x)
        assert err<=1e-5
        states.append(coded(s,g))
        errs.append(err)
    a=np.stack(states)
    y=symmetric(a+sigma*(rng.normal(size=a.shape)+1j*rng.normal(size=a.shape)))
    write_npz(path,seed=SEED+i,snr=snr,sigma=sigma,x=x,y=y,max_res=max(errs),
              seconds=wall()-t0,cpu=cpu()-p0,split='train' if i<SPLIT else 'diagnosis')
    print(i,round(wall()-t0,2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    t0=wall()
    with ProcessPoolExecutor(args.workers) as pool: list(pool.map(generate,range(TOTAL)))
    write_json(ART/'generation.json',dict(wall_s=wall()-t0,workers=args.workers,count=TOTAL))
