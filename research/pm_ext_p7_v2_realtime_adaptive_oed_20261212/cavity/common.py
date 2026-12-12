"""Shared label-free operators and schedule for the P7-v2 closed PEC panel."""
import os, sys, hashlib, json
for k0 in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k0]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from time import perf_counter, process_time
from datetime import datetime, timezone
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P7=ROOT/'research/pm_ext_p7_adaptive_codebook_20261212/cavity'
sys.path.insert(0,str(P7))
from core import (np, BASE, OLD, build_model, prior, greedy, transfer_jac, ACTIVE4, N,
                  read, write_npz, write_json, load, load_transfer, z_to_s, upper,
                  time_budget, hardware_loads, make_model, Verified, EmptyCalibratedModel)
from score_window import Holdouts, save_csv
from network import upper_jac
from inverse import _ReciprocalCoordinates
from design import H2_FREQUENCY, HOLDOUT_SIGMA, wave_noise, noise, loads
from acquire import rms
from scipy.linalg import cholesky, cho_factor, cho_solve
import scipy
WORK=ROOT/'.artifacts'/HERE.parent.name/'cavity'
CONFIG=dict(geometry='closed_modal',geometry_config=json.loads((BASE/'config_closed_modal_dual.json').read_text()))
FLOOR=.00019375968996206377
WIDTH=.24
NAMES=tuple(f'qsp{i:02d}' for i in range(1,11))
KS=(8,12,16,24)
SNRS=(70,80)
MAIN=('random','empty','fi','serial','async')
EXTRA=('exploit','serial_bias','exploit_bias')
BATCH=4
def now():return datetime.now(timezone.utc).isoformat()
def hashfile(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def progress(msg):print(now(),msg,flush=True)
def key(name,snr,k,arm):return f'{name}__s{snr}__k{k}__{arm}'
def jobs(oracle=False):
    for name in NAMES:
        for snr in SNRS:
            for k in KS:
                for arm in (('oracle',) if oracle else MAIN+(EXTRA if k==24 else ())):
                    yield name,snr,k,arm
def all_jobs():return list(jobs())+list(jobs(True))
def pattern():
    u=np.random.default_rng(712122700).permutation(3**8)[:N+8]
    codes=(u[:,None]//(3**np.arange(8)))%3
    return codes[:N],codes[N:]
def realwave(a):
    z=upper(a)
    return np.concatenate((z.real,z.imag),axis=-1)
def t0(k):
    ref=time_budget(4,k,70)
    assert abs(ref['blank_s']-1.032)<1e-12
    return (k/2-1.032-.012*k)/(4*k)
def thermal(snr,d):
    return 10**(-snr/20)/np.sqrt(2.)*np.sqrt(.1/d)
def predict_sigma(snr,d):
    return np.hypot(thermal(snr,d),FLOOR)
def center_grid(n):return np.stack(np.meshgrid(*([(np.arange(n)+.5)/n-.5]*3),indexing='ij'),axis=-1)
def public_grid():
    start=perf_counter()
    m=make_model('closed_modal',geometry_config=CONFIG['geometry_config'])
    z0,dz=m.forward(np.zeros(216),jac=True)
    codes,_=pattern()
    gamma=hardware_loads(codes,ron=2,loss=1)
    s0,ds0=z_to_s(z0,dz)
    J=transfer_jac(s0,ds0,gamma)
    JP=transfer_jac(s0,_ReciprocalCoordinates(12).jacobian,gamma)
    P=prior(m)
    f0=realwave(load(s0,ACTIVE4,gamma)[0])
    # The two discretizations share exactly the same empty Z in this modal fixture.
    result=dict(codes=codes,gamma=gamma,z_empty_coarse=z0,z_empty_fine=z0,
                s0=s0,axes=np.stack(m.axes),prior=P,wave0=f0,J=J,FI=(J*J).sum(1))
    return m,result,JP,perf_counter()-start
def make_design(work):
    start=perf_counter()
    m,pub,JP,elapsed=public_grid()
    log=dict(setup_s=elapsed,designs=[])
    for k in KS:
        for snr in SNRS:
            for name,j,P in (('empty',pub['J'],pub['prior']),('fi',JP,np.eye(156)/.06**2)):
                t=perf_counter(); c=process_time()
                ids,gains=greedy(j/predict_sigma(snr,t0(k)),P,[],k)
                log['designs'].append(dict(k=k,snr=snr,arm=name,cpu_s=process_time()-c,wall_s=perf_counter()-t,
                                           order=ids,logdet=sum(gains)))
                pub[f'{name}_{snr}_{k}']=np.asarray(ids,dtype=int)
        progress(f'static D, K={k}')
    write_npz(work/'public.npz',**pub)
    log['overall_s']=perf_counter()-start
    write_json(work/'design.json',log)
    return pub
def seal(work,oracle):
    before=work/'online_seal.json'
    dest=work/('seal.json' if oracle else 'online_seal.json')
    if oracle:verify(work,False)
    names=[key(*j) for j in (all_jobs() if oracle else jobs())]
    files={}
    for folder in ('scans','predictions'):
        for name in names:
            path=work/folder/(name+'.npz')
            if not path.exists():raise RuntimeError('missing '+str(path))
            files[str(path.relative_to(work))]=hashfile(path)
    for name in ('public.npz','prediction_geometry.npz','design.json','input_receipt.json'):
        files[name]=hashfile(work/name)
    packed=dict(time=now(),jobs=names,n=len(names),files=files)
    if dest.exists():
        assert json.loads(dest.read_text())['files']==files
    else:
        write_json(dest,packed)
    progress(f'sealed {len(names)} predictions')
def verify(work,oracle=True):
    receipt=json.loads((work/('seal.json' if oracle else 'online_seal.json')).read_text())
    assert receipt['jobs']==[key(*j) for j in (all_jobs() if oracle else jobs())]
    for name,digest in receipt['files'].items():
        assert hashfile(work/name)==digest,name
    return receipt
