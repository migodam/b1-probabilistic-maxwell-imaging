"""P5-v2 independent 24^3 data. Only a nominal codebook crosses the benchmark boundary."""
import os
for v in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import argparse, json, sys, time, platform
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
BENCH = RESEARCH / 'port_maxwell_highres_3d_benchmark_20261211'
ART = RESEARCH.parent / '.artifacts'
sys.path.insert(0, str(BENCH))
from contract import FREQUENCIES, load_states, coded, held_probe_response, acquisition_times, write_npz, write_json
from physics import Fixture, SIDE
from sample_order import FAMILIES, COUNTS, BASE, stream
clock = time.perf_counter
cpu = time.process_time


def rotation(g):
    return Rotation.random(random_state=g).as_matrix()


def direction(g):
    v = g.normal(size=3)
    return v / np.linalg.norm(v)


def shape_function(kind, g, peak):
    """Continuous geometry in wavelengths at 3 GHz. Values are Re(epsilon)-1."""
    def frame(size, extent):
        q = rotation(g)
        limit = np.minimum(.30, .59-np.minimum(.57, np.abs(q) @ np.asarray(extent)))
        return (g.uniform(-limit,limit), q, size)

    def coords(p, ref):
        center, q, a = ref
        return ((p - center) @ q) / a

    if kind == 'polytope':
        parts = []
        for i in range(g.integers(1,5)):
            a = g.uniform(.135,.29,3)
            ref = frame(a,a)
            cuts = np.stack([direction(g) for _ in range(g.integers(5,12))])
            dist = g.uniform(.64,1.19,len(cuts))
            parts.append((ref, cuts, dist, peak if i==0 else g.uniform(.2,peak)))
        def poly(p):
            x = np.zeros(len(p))
            for ref, cuts, dist, amp in parts:
                u = coords(p,ref)
                mask = (np.abs(u)<1).all(1)
                sel = np.flatnonzero(mask)
                mask[sel] = (u[sel] @ cuts.T < dist).all(1)
                x[mask] = np.maximum(x[mask],amp)
            return x
        return poly
    if kind in ('shell','eccentric'):
        a = g.uniform(.285,.44,3)
        ref = frame(a, .78*a)
        power = g.uniform(2.3,4.9)
        shear = g.uniform(-.17,.17)
        shift = g.uniform(.08,.22)*direction(g)
        q = rotation(g)
        inner = g.uniform(.47,.76,3)
        outline = g.uniform(.2, min(peak,2.5))
        middle = g.uniform(outline,peak)
        def shell(p):
            u = coords(p,ref)
            u[:,0] += shear * np.sin(2.7*u[:,1]) * np.cos(2.2*u[:,2])
            outer = (np.abs(u)**power).sum(1)<1
            v = ((u-shift) @ q)/inner
            if kind=='shell':
                return peak * (outer & ((np.abs(v)**power).sum(1)>=1))
            zone = (np.abs(v)**2.15).sum(1)<1.20
            core = np.sum((v-[.18,-.09,.13])**2,axis=1)<.50
            return outer*np.where(core,peak,np.where(zone,middle,outline))
        return shell
    if kind == 'columns':
        pieces = []
        for i in range(g.integers(2,6)):
            a = np.r_[g.uniform(.067,.13,2),g.uniform(.25,.47)]
            ref = frame(a,a)
            pieces.append((ref,peak if i==0 else g.uniform(.2,peak),g.uniform(-.15,.15)))
        def cylinders(p):
            x = np.zeros(len(p))
            for ref, amp, taper in pieces:
                u = coords(p,ref)
                mask = (np.abs(u[:,2]) < 1) & ((u[:,:2]**2).sum(1)<(1+taper*u[:,2])**2)
                x[mask] = np.maximum(x[mask],amp)
            return x
        return cylinders
    if kind != 'graded':
        raise ValueError(kind)
    parts = []
    for i in range(g.integers(2,5)):
        a = g.uniform(.18,.37,3)
        ref = frame(a,a*.77)
        parts.append((ref,peak if i==0 else g.uniform(.2,peak)))
    def graded(p):
        x = np.zeros(len(p))
        for ref, amp in parts:
            r = np.sqrt((coords(p,ref)**2).sum(1))
            t = np.clip((r-.38)/.62,0,1)
            x = np.maximum(x, np.where(r<1,.2+(amp-.2)*(1-t*t*(3-2*t)),0))
        return x
    return graded


def sample(split, i):
    family = FAMILIES[i%5]
    seed = BASE[split]+i
    shape_rng, amplitude_rng, setup_rng, obs_rng, h1_rng, h2_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6))
    if split=='ood':
        peak = 8.
    elif split=='train':
        # Balanced strata with a cyclic permutation of peak levels in each family.
        rank = (17*(i//5) + 7*(i%5)+11) % 40
        peak = .2 + 5.3*rank/39
    else:
        peak = amplitude_rng.uniform(.8,5.5)
    if family=='eccentric' and split!='ood':
        # Keep a high-contrast subpopulation for strong embedded inclusions.
        peak = 2.8+(peak-.2)*(5.5-2.8)/5.3
    fn = shape_function(family, shape_rng, peak)
    axis = (np.arange(96)+.5-48)*(SIDE/96)
    xx = np.empty((96,96,96))
    for j in range(0,96,8):
        p = np.stack(np.meshgrid(axis[j:j+8],axis,axis,indexing='ij'),-1).reshape(-1,3)
        xx[j:j+8] = fn(p).reshape(8,96,96)
    x24 = xx.reshape(24,4,24,4,24,4).mean(axis=(1,3,5))
    x12 = x24.reshape(12,2,12,2,12,2).mean(axis=(1,3,5))
    snr = (70,80)[i%2] if split!='ood' else 70
    sigma = float(acquisition_times(snr)['coded']['thermal_sigma'])
    tolerance = setup_rng.uniform(.995,1.005,(12,3,3))
    return (dict(x24=x24, x12=x12, family=family, seed=seed, snr=snr, sigma=sigma),
            tolerance, (obs_rng,h1_rng,h2_rng), peak)


def measured(z,sigma,g,reciprocal):
    if reciprocal:
        i,j = np.triu_indices(4)
        v = measured(z[...,i,j],sigma,g,False)
        out = np.empty_like(z)
        out[...,i,j] = out[...,j,i] = v
        return out
    return z+sigma*(g.normal(size=z.shape)+1j*g.normal(size=z.shape))


@lru_cache(maxsize=5)
def model(freq, device):
    if device=='hybrid_mps':
        from strong_mps import HybridMPSFixture
        return HybridMPSFixture(24,freq,fine=True,held=True,fft_workers=1)
    if device=='mps':
        from mps_physics import MPSFixture
        return MPSFixture(24,freq,fine=True,held=True,fft_workers=1)
    if device=='cuda':
        from cuda_grid import Grid
        return Grid(freq)
    return Fixture(24,freq,fine=True,held=True,fft_workers=1)


def generate(split,i,device,codes,out,before_frequency=None):
    item = f'{split}/{i:04d}'
    path = out/(item+'.npz')
    meta = out/'audit'/(item+'.json')
    if path.exists() and meta.exists():
        return
    t0,p0 = clock(),cpu()
    packet,tol,rng,peak = sample(split,i)
    geom = clock()-t0
    obs,h1,h2,rows = [],[],None,[]
    for f in FREQUENCIES[:4 if split=='train' else 5]:
        if before_frequency is not None:
            before_frequency()
        st = clock()
        fixture = model(f,device)
        setup = clock()-st
        ledger = dict(fixture.ledger)
        s,_,cache,err = fixture.evaluate(packet['x24'].ravel())
        if not np.isfinite(s).all() or not np.isfinite(err) or err>1e-5:
            raise RuntimeError(f'{item} {f} GHz residual {err}')
        gamma = load_states(codes,f,tol)
        w = coded(s[:16,:16],gamma)
        if f != FREQUENCIES[-1]:
            obs.append(w)
            if split!='train':
                h1.append(held_probe_response(s, gamma))
        else:
            h2 = w
        costs = {k:float(v-ledger.get(k,0)) for k,v in fixture.ledger.items()
                 if k not in ('mps_driver_bytes_sampled',)}
        rows.append(dict(freq=f, setup_s=setup, total_s=clock()-st,
                         **fixture.last_audit, ledger=costs))
        del cache
    sigma = packet['sigma']
    packet['y'] = measured(np.array(obs),sigma,rng[0],True)
    if split!='train':
        packet['h1'] = measured(np.array(h1),sigma,rng[1],False)
        packet['h2'] = measured(h2,sigma,rng[2],True)
    receipt = dict(item=item, seed=packet['seed'], family=packet['family'], snr=packet['snr'],
                   nominal_peak_contrast=peak, max_x24=float(np.max(packet['x24'])),
                   device=device, geom_s=geom, frequencies=rows, max_residual=max(
                       r['max_original_residual'] for r in rows), wall_s=clock()-t0,cpu_s=cpu()-p0)
    write_json(meta,receipt)
    write_npz(path,**packet)
    print(item,packet['family'],device,round(receipt['wall_s'],2),f"{receipt['max_residual']:.2e}",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=('mps','hybrid_mps','cuda','cpu'),default='cuda')
    ap.add_argument('--out',type=Path,default=ART/HERE.parent.name/'data')
    ap.add_argument('--design',type=Path,default=ART/BENCH.name/'legal'/'design.npz')
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--stop',type=int,default=230)
    ap.add_argument('--pause-file',type=Path)
    args = ap.parse_args()
    if not 0<=args.start<args.stop<=sum(COUNTS.values()):
        ap.error('Choose a nonempty stream interval in [0,230).')
    start = clock()
    import torch
    torch.set_num_threads(1)
    with np.load(args.design,allow_pickle=False) as d:
        assert tuple(d['frequency_ghz']) == tuple(FREQUENCIES[:4])
        assert int(d['n_truth'])==24 and int(d['n'])==12
        codes = d['codes']
    assert codes.shape==(24,12)
    machine = torch.cuda.get_device_name() if args.device=='cuda' else platform.machine()
    cfg = dict(torch=str(torch.__version__), numpy=np.__version__, device=args.device,
               hardware=machine, start=args.start, stop=args.stop, system=platform.platform())
    print(json.dumps(cfg),flush=True)
    run = args.out/'audit'/f'run_{args.device}_{args.start:04d}.json'
    write_json(run,cfg)
    following=args.start
    for k,(split,i) in enumerate(stream()):
        if k<args.start or k>=args.stop:
            continue
        if args.pause_file and args.pause_file.exists():
            break
        generate(split,i,args.device,codes,args.out)
        following=k+1
    if args.device=='cuda':
        cfg['torch_peak_bytes'] = int(torch.cuda.max_memory_allocated())
    if args.device.endswith('mps'):
        cfg['mps_driver_bytes_at_exit'] = int(torch.mps.driver_allocated_memory())
    cfg.update(wall_s=clock()-start,complete=following==args.stop,next_offset=following)
    write_json(run,cfg)
    print('stream finished' if cfg['complete'] else 'stream paused',cfg['wall_s'],flush=True)


if __name__=='__main__':
    main()
