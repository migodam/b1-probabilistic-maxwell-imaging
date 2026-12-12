"""Generate the six frozen seam-panel measurements and paired counterfactuals. This process never opens any reconstruction."""
import os, sys, time
clock = time.perf_counter
proc = time.process_time
BEGIN, CPU0 = clock(), proc()
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, json, platform, subprocess
from pathlib import Path
from datetime import datetime, timezone, timedelta
from functools import lru_cache
import numpy as np
import scipy, torch
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
BENCH = STUDY.parent/'port_maxwell_highres_3d_benchmark_20261211'
DEFAULT = ROOT/'.artifacts'/STUDY.name/'seam_panel'
sys.path[:0] = [str(HERE),str(BENCH),str(STUDY/'data')]
from contract import (ACTIVE, PORT_COUNT, FIT_FREQS, FREQUENCIES, acquisition_times,
                      coded, load_states, held_probe_response, write_npz, write_json)
from acquire import parent_grid, thermal
from physics import SIDE
from strong_mps import HybridMPSFixture
from geometry import volume

def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


class Pace:
    def __init__(self, budget):
        self.budget = budget
        self.paced = self.pressure = 0.
        self.events = 0

    def wait(self):
        start = clock()
        while True:
            extra = (proc()-CPU0)/self.budget - (clock()-BEGIN)
            if extra < .04:
                break
            time.sleep(min(extra, 3.))
        self.paced += clock()-start
        start = clock()
        while True:
            pressure = int(subprocess.check_output(
                ['sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True))
            if pressure <= 1 and os.getloadavg()[0] < 30:
                break
            self.events += 1
            torch.mps.empty_cache()
            time.sleep(10)
        self.pressure += clock()-start


@lru_cache(maxsize=5)
def fixture(freq):
    return HybridMPSFixture(24, freq, fine=True, held=True, fft_workers=1)


def acquire_material(item, cfg, codes, dest, pace):
    name, seed = item['name'], item['seed']
    meta = dest/'vault'/(name+'_audit.json')
    vault = dest/'vault'/(name+'.npz')
    legal = dest/'legal'/(name+'.npz')
    if legal.exists():
        assert meta.is_file() and vault.is_file()
        prev = json.loads(meta.read_text())
        assert prev['target']==name and prev['seed']==seed and len(prev['true_solver'])==len(prev['cf_solver'])==5
        print(name,'already completed',flush=True)
        return
    start, cpu_start = clock(), proc()
    p0, m0 = pace.paced, pace.pressure
    private = volume(name,seed,SIDE)
    fine = private['x_fine']
    private['x_projected'] = parent_grid(fine)
    cf_fine = private['cf_x_fine']
    private['cf_x_projected'] = parent_grid(cf_fine)
    geom = clock()-start
    rng = np.random.default_rng(seed)
    tolerance = rng.uniform(.995,1.005,(PORT_COUNT-len(ACTIVE),3,3))
    # Draw exactly one instrument realization. Each state starts from its own
    # air solve with no inherited fields or Krylov vectors.
    clean = {k:[] for k in ('coded','fixed','ideal','h1','blank_h1')}
    other = {k:[] for k in ('coded','h1')}
    states, cf_states, audit, cf_audit = [], [], [], []
    for f in FREQUENCIES:
        gamma = load_states(codes,f,tolerance)
        for role,material,store,logs,signals in (
                ('main',fine,states,audit,clean),('cf',cf_fine,cf_states,cf_audit,other)):
            pace.wait()
            t0,cpu0 = clock(),proc()
            op = fixture(f)
            setup = clock()-t0
            ledger = dict(op.ledger)
            s,_,cache,residual = op.evaluate(material.ravel())
            del cache
            diag = op.last_audit
            err = np.asarray(diag['per_rhs_original_residuals'])
            assert err.shape==(18,) and np.isfinite(err).all()
            if (not np.isfinite(s).all() or err.min()<0 or err.max()!=residual
                    or residual>cfg['per_rhs_max']):
                raise ArithmeticError(f'{name} {role} {f} GHz failed original field audit')
            main = s[:PORT_COUNT,:PORT_COUNT]
            wave = coded(main,gamma)
            if f in FIT_FREQS:
                signals['coded'].append(wave)
                signals['h1'].append(held_probe_response(s,gamma))
                if role=='main':
                    clean['fixed'].append(main[np.ix_(ACTIVE,ACTIVE)])
                    clean['ideal'].append(main)
                    clean['blank_h1'].append(held_probe_response(op.background_S,gamma))
            else:
                signals['h2'] = wave
                if role=='main':
                    clean['blank_h2'] = coded(op.background_S[:PORT_COUNT,:PORT_COUNT],gamma)
            store.append(s.copy())
            changes = {k:float(v-ledger.get(k,0)) for k,v in op.ledger.items()
                       if k!='mps_driver_bytes_sampled'}
            logs.append(dict(frequency=f, max_singular_S16=diag['main_spectral_norm_s'],
                             **diag,ledger=changes,setup_s=setup,wall_s=clock()-t0,cpu_s=proc()-cpu0))
            print(name,role,f,'GHz',round(logs[-1]['wall_s'],2),'s',f'{residual:.3e}',flush=True)
    t0 = clock()
    clean = {k:np.asarray(v) for k,v in clean.items()}
    other = {k:np.asarray(v) for k,v in other.items()}
    private.update(tolerance=tolerance,fine_s=np.array(states),cf_fine_s=np.array(cf_states),
                   h1_blank=clean['blank_h1'],h2_blank=clean['blank_h2'])
    for key in ('coded','h1','h2'):
        private['cf_'+key+'_clean'] = other[key]
        private['delta_'+key] = clean[key]-other[key]
    # In-memory consistency of the shared instrument and port readout.
    for j,f in enumerate(FREQUENCIES):
        gamma = load_states(codes,f,tolerance)
        for store,signals in ((states,clean),(cf_states,other)):
            s = store[j]
            if f in FIT_FREQS:
                assert np.array_equal(signals['coded'][j], coded(s[:16,:16],gamma))
                assert np.array_equal(signals['h1'][j], held_probe_response(s,gamma))
            else:
                assert np.array_equal(signals['h2'], coded(s[:16,:16],gamma))
    assert np.array_equal(private['cf_x_projected'],cf_fine.reshape(12,2,12,2,12,2).mean(axis=(1,3,5)))
    assert np.array_equal(private['delta_x'],fine-cf_fine)
    assert np.array_equal(private['roi_mask'],private['delta_x']!=0)
    assert not np.any(private['void_mask']&private['core_mask'])
    # Keep the entire standard draw order, including the two nonreleased modalities.
    modalities = ('coded','fixed','ideal','h1','h2')
    draws = {k:thermal(rng,clean[k].shape,symmetric=k!='h1') for k in modalities}
    for k in modalities:
        private[k+'_clean']=clean[k]
    online = {}
    for snr in cfg['snr']:
        sigma = acquisition_times(snr)['coded']['thermal_sigma']
        for key in ('coded','h1','h2'):
            target = online if key=='coded' else private
            target[f'{key}_{snr}']=clean[key]+sigma*draws[key]
            target[f'{key}_sigma_{snr}']=sigma
    assert set(online)=={'coded_70','coded_80','coded_sigma_70','coded_sigma_80'}
    for key,shape in [('coded',(4,24,4,4)),('h1',(4,24,2,4)),('h2',(24,4,4))]:
        assert clean[key].shape==shape
        target = online if key=='coded' else private
        for snr in cfg['snr']:
            z = target[f'{key}_{snr}']
            assert z.shape==shape and np.isfinite(z).all() and np.iscomplexobj(z)
            noise = (z-clean[key])/target[f'{key}_sigma_{snr}']
            assert np.max(np.abs(noise-draws[key])) < 1.e-10
    assert np.array_equal(private['x_projected'],fine.reshape(12,2,12,2,12,2).mean(axis=(1,3,5)))
    # Validate both packets in memory. A finished vault array is never re-opened here.
    with (HERE/'fields.csv').open() as f:
        schema = list(csv.DictReader(f))
    for group,packet in [('legal',online),('vault',private)]:
        expected = {row['key']:row for row in schema if row['group']==group}
        assert set(packet)==set(expected)
        for key,row in expected.items():
            shape = () if row['shape']=='scalar' else tuple(map(int,row['shape'].split(',')))
            value = np.asarray(packet[key])
            assert value.shape==shape and value.dtype==np.dtype(row['dtype'])
            assert np.isfinite(value).all()
    packing = clock()-t0
    write_npz(vault,**private)
    seconds = clock()-start
    gated = pace.paced-p0
    paused = pace.pressure-m0
    entry = dict(target=name,seed=seed,seconds=seconds,active_s=seconds-gated-paused,
                 cpu_s=proc()-cpu_start,geometry_s=geom,packing_s=packing,paced_s=gated,
                 pressure_check_wait_s=paused,true_solver=audit,cf_solver=cf_audit,backend='hybrid_mps',
                 verified_in_memory=['peer_noise_and_scales','projection','legal_key_set',
                                     'disjoint_masks','per_rhs_original_equation','field_schema',
                                     'paired_nominal_codes_and_tolerance','roi_support_and_sign','two_state_readout'])
    write_json(meta,entry)
    write_npz(legal,**online)
    print(name,'online file closed',timestamp(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--design',type=Path,default=ROOT/'.artifacts'/BENCH.name/'legal/design.npz')
    p.add_argument('--cpu-fraction',type=float,default=.22)
    a=p.parse_args()
    if not (0<a.cpu_fraction<=.24):
        p.error('CPU fraction must be in (0,.24].')
    if sys.platform!='darwin' or not torch.backends.mps.is_available():
        raise RuntimeError('This acquisition uses the Apple MPS backend.')
    if os.getpriority(os.PRIO_PROCESS,0)<19:
        os.setpriority(os.PRIO_PROCESS,0,19)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=json.loads((HERE/'freeze.json').read_text())
    assert datetime.fromisoformat(cfg['time_SGT']) < datetime.fromisoformat(timestamp())
    assert cfg['group']=='pm_p5v2_seam_panel_20261213'
    assert [(item['name'],item['seed']) for item in cfg['items']]==[(f'seam{i:02d}',261213581+i) for i in range(6)]
    assert cfg['delta']=='main minus counterfactual' and cfg['subdivisions']==4
    assert tuple(cfg['freq_ghz'])==FREQUENCIES and cfg['snr']==[70,80]
    with np.load(a.design,allow_pickle=False) as d:
        assert tuple(d['frequency_ghz'])==FIT_FREQS and float(d['hold_frequency_ghz'])==FREQUENCIES[-1]
        assert int(d['n_truth'])==24 and int(d['n'])==12 and SIDE==1.25
        codes=d['codes']
    assert codes.shape==(24,12)
    pace=Pace(a.cpu_fraction)
    run=dict(start_SGT=timestamp(),before_main_s=clock()-BEGIN,device='hybrid_mps',
             hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
             os=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),
             numpy=np.__version__,scipy=scipy.__version__,threads=torch.get_num_threads(),fft_workers=1,
             nice=os.getpriority(os.PRIO_PROCESS,0),average_cpu_limit=a.cpu_fraction,
             names=[d['name'] for d in cfg['items']])
    audit_dir=a.out/'audit'
    audit_dir.mkdir(parents=True,exist_ok=True)
    dest=audit_dir/f"run_{len(list(audit_dir.glob('run_*.json'))):02d}.json"
    if all((a.out/'legal'/f'{name}.npz').is_file() for name in run['names']):
        print('All six files already present.')
        return
    write_json(dest,run)
    try:
        for item in cfg['items']:
            pace.wait()
            acquire_material(item,cfg,codes,a.out,pace)
        pace.wait()
        run['complete']=True
    except BaseException as exc:
        run.update(complete=False,exception=type(exc).__name__)
        raise
    finally:
        run.update(end_SGT=timestamp(),wall_s=clock()-BEGIN,cpu_s=proc()-CPU0,
                   paced_s=pace.paced,pressure_check_wait_s=pace.pressure,pressure_events=pace.events,
                   mps_driver_bytes_at_exit=torch.mps.driver_allocated_memory())
        write_json(dest,run)
        print('worker finished',round(run['wall_s'],2),'s',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable acquisition assertions')
    main()
