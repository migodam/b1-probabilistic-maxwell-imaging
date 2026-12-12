"""Forecast frozen H1 and H2 with the parent solver, without access to the vault."""
from itertools import product
from pathlib import Path
from datetime import datetime, timezone
from time import process_time, perf_counter
import argparse
import os
import json

for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from baseline_a import TARGETS, NOISE, SOURCE, HERE, OUT, ARCHIVE, BASELINES, CAP
from contract import write_json, write_npz
from reconstruct import estimate, fixtures

PRIMARY = (*BASELINES,'som','tsom','pf')
ALL = (*PRIMARY,*ARCHIVE)
SHAPES = {'x':(12,12,12), 'h1':(4,24,2,4), 'h2':(24,4,4), 's_fit':(4,16,16)}
META = ('seconds','cpu_seconds','iterations','objective','mvp','stage1_seconds',
        'stage1_wall_s_allocated_cv','stop','wall_total','state_defect')


def fit_data(out,name,snr,arm):
    file = out/'fit'/f'{name}_{snr}_{arm}.npz'
    with np.load(file,allow_pickle=False) as data:
        d = {k:data[k].item() for k in META}
        x = data['x']
        for k,v in [('target',name),('snr_db',snr),('method',arm)]:
            if k in data and data[k].item() != v:
                raise ValueError(f'Misidentified {file}: {k}')
        if 'cap_seconds' in data and float(data['cap_seconds']) != CAP:
            raise ValueError(f'Wrong fit limit in {file}')
        if arm not in ARCHIVE and 'trace' in data:
            tr = data['trace']
            i = int(data['selected'])
            if (tr.ndim!=2 or tr.shape[1]!=6 or not np.isfinite(tr).all()
                    or np.any(np.diff(tr[:,0]) < 0) or tr[:,0].max()>CAP or tr[:,4].max()>1e-5):
                raise ValueError(f'Invalid audit trajectory {file}')
            expected = len(tr)-1 if arm in BASELINES else int(np.argmin(tr[:,3]))
            row = np.array([d[k] for k in ('seconds','cpu_seconds','iterations','objective','state_defect','mvp')])
            if i != expected or not np.array_equal(tr[i],row) or not np.array_equal(x.ravel(),data['materials'][i].ravel()):
                raise ValueError(f'Selection does not follow frozen rule {file}')
            d.update(eligible_points=len(tr),first_seconds=tr[0,0],last_eligible_seconds=tr[-1,0],
                     trace_index=i,max_eligible_defect=np.max(tr[:,4]))
        for k in ('cpu_total','total_evaluated_mvp','stage1_cpu_seconds','trace_index','eligible_points','first_seconds','next_seconds',
                  'final_eval','optimality','fixture_shared_setup_seconds','original_method','source_trace'):
            if k in data:
                d[k] = data[k].item()
    if x.shape != SHAPES['x'] or not np.isrealobj(x) or not np.isfinite(x).all() or x.min()<0 or x.max()>5.5:
        raise ValueError(f'Invalid material in {file}')
    if not 0 <= d['stage1_seconds'] <= d['seconds'] <= CAP:
        raise ValueError(f'Budget exceeded in {file}')
    for key in META:
        if key == 'stop' or (arm in ARCHIVE and key in ('wall_total','state_defect')):
            continue
        if not np.isfinite(d[key]) or d[key] < 0:
            raise ValueError(f'Invalid {key} in {file}')
    if arm not in ARCHIVE and (d['state_defect'] > 1e-5 or d['wall_total'] < d['seconds']-1e-6):
        raise ValueError(f'Invalid audit in {file}')
    d.update(target=name,snr_db=snr,method=arm,acquisition_seconds=48.,cap_seconds=CAP)
    return x, d


def check(out,name,snr,arm):
    x,meta = fit_data(out,name,snr,arm)
    path = out/'predictions'/f'{name}_{snr}_{arm}.npz'
    with np.load(path,allow_pickle=False) as p:
        for k,shape in SHAPES.items():
            a = p[k]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f'Invalid {k} in {path}')
        if not np.array_equal(p['x'],x):
            raise ValueError(f'Material changed after prediction {path}')
        for k,v in meta.items():
            if p[k].item() != v and not (isinstance(v,float) and np.isnan(v) and np.isnan(p[k].item())):
                raise ValueError(f'{k} changed after prediction {path}')
        for k in ('prediction_state_residual','prediction_seconds','prediction_cpu_seconds','prediction_mvp'):
            meta[k] = p[k].item()
            if not np.isfinite(meta[k]) or meta[k]<0:
                raise ValueError(f'Invalid {k} in {path}')
        if meta['prediction_state_residual'] > 1e-5:
            raise ValueError(f'Failed physical residual in {path}')
    return meta


class _Capture:
    """Retain the parent solver's open fields until post-forecast diagnostics."""
    def __init__(self, fixture):
        self.f = fixture
        self.ledger = fixture.ledger
        self.cache = None

    def evaluate(self, x):
        result = self.f.evaluate(x)
        self.cache = result[2]
        return result


def export_current(out,stem,models,x,s):
    """Temporary cache of *training* matched currents, independent of labels."""
    started = perf_counter()
    currents = np.empty((4,5184,16),np.complex64)
    gaps = []
    for k,model in enumerate(models[:4]):
        f = model.f
        z = model.cache['impedance'][:16,:16]
        field = model.cache['fields'][:16].reshape(16,3,-1)
        j = (f.alpha*x.ravel()*field).reshape(16,-1).T
        currents[k] = j @ np.linalg.solve(np.eye(16)+z,2*np.eye(16))
        cw = f.port_factor*(f._P @ f._B128_t[:16])
        ds = s[k] - f.background_S[:16,:16]
        gap = np.linalg.norm(ds-cw@currents[k])/max(np.linalg.norm(ds),1e-12)
        if not np.isfinite(gap) or gap > 2e-6:
            raise ValueError(f'Invalid matched current {stem} {k} {gap}')
        gaps.append(gap)
    folder = out/'currents'
    folder.mkdir(exist_ok=True)
    tmp = folder/f'{stem}.tmp.npy'
    np.save(tmp,currents,allow_pickle=False)
    os.replace(tmp,folder/f'{stem}.npy')
    return dict(matched_current_max_relative_gap=max(gaps),
                matched_current_export_seconds=perf_counter()-started)


def forecast(source,out,methods,available=False):
    if (out/'sealed_predictions.json').exists():
        raise FileExistsError('Already sealed')
    with np.load(source/'legal'/'design.npz',allow_pickle=False) as design:
        n,gamma = int(design['n']),design['gamma']
    if n != 12:
        raise ValueError('Expected 12³ parent design')
    start = perf_counter()
    model = fixtures(n,held=True)
    setup = perf_counter()-start
    for name,snr,arm in product(TARGETS,NOISE,methods):
        path = out/'predictions'/f'{name}_{snr}_{arm}.npz'
        if path.exists():
            check(out,name,snr,arm)
            continue
        if available and not (out/'fit'/path.name).exists():
            print(f'Pending selected candidate {path.name}',flush=True)
            continue
        x,meta = fit_data(out,name,snr,arm)
        active = model if arm in ARCHIVE else tuple(_Capture(f) for f in model)
        cpu = process_time()
        s,h1,h2,res,sec,mvp = estimate(x.ravel(),active,gamma)
        cpu = process_time()-cpu
        if arm not in ARCHIVE:
            meta.update(export_current(out,path.stem,active,x,s))
        write_npz(path,x=x,s_fit=s,h1=h1,h2=h2,prediction_state_residual=res,
                  prediction_seconds=sec,prediction_cpu_seconds=cpu,
                  prediction_mvp=mvp,prediction_shared_setup_seconds=setup,**meta)
        check(out,name,snr,arm)
        print(f'{path.name} forecast {sec:.3f} s, max VIE {res:.2e}',flush=True)


def seal(out,methods):
    path = out/'sealed_predictions.json'
    if path.exists():
        raise FileExistsError(path)
    if len(set(methods)) != len(methods) or not set(ALL).issubset(methods):
        raise ValueError('Seal requires all primary and archival arms')
    files,admitted = [],[]
    for t,s,m in product(TARGETS,NOISE,methods):
        admitted.append(check(out,t,s,m))
        files.append(f'predictions/{t}_{s}_{m}.npz')
    receipt = dict(complete=True,sealed_at_utc=datetime.now(timezone.utc).isoformat(),
                   targets=list(TARGETS),snrs=list(NOISE),methods=list(methods),
                   historical=list(ARCHIVE),cap_seconds=CAP,acquisition_seconds=48.,
                   max_forecast_defect=max(r['prediction_state_residual'] for r in admitted),
                   max_selected_seconds=max(r['seconds'] for r in admitted),
                   count=len(files),files=files)
    write_json(path,receipt)
    print(f'Sealed {len(files)} predictions, no vault inputs')


def verified(out):
    d = json.loads((out/'sealed_predictions.json').read_text())
    methods = tuple(d['methods'])
    if (d.get('complete') is not True or not set(ALL).issubset(methods) or
            len(set(methods)) != len(methods) or tuple(d['targets']) != TARGETS or
            tuple(d['snrs']) != NOISE or d['cap_seconds'] != CAP):
        raise ValueError('Incomplete or incompatible seal')
    files = {(t,s,m):f'predictions/{t}_{s}_{m}.npz' for t,s,m in product(TARGETS,NOISE,methods)}
    if sorted(files.values()) != sorted(d['files']) or len(files) != d['count']:
        raise ValueError('Manifest mismatch')
    for key in files:
        check(out,*key)
    return d,{k:out/v for k,v in files.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--methods',nargs='+',default=ALL)
    p.add_argument('--seal',action='store_true')
    p.add_argument('--available',action='store_true',help='Skip absent candidates during an incremental predicted-wave pass')
    args = p.parse_args()
    if args.seal:
        seal(args.out,args.methods)
    else:
        forecast(args.source,args.out,args.methods,args.available)
