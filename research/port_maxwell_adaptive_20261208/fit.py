"""Blind bounded Gauss-Newton material fitting from legal original-wave packets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import least_squares

from geometry import ALPHA_MAX, FIT_FREQUENCIES, INVERSION, KNOTS, N_FIT, basis
from network import CONDITIONS, METHODS, Chart, calibrate, independent, pack, predict, science_inputs
from reference import RUN, engine_class


@lru_cache(maxsize=4)
def em_model(d, n, f):
    engine = engine_class(d)(n, f, kind='inverse')
    return engine, basis(engine.grid)


def regularizer(d):
    axis_count = KNOTS[d]-2
    indices = np.arange(axis_count**d).reshape((axis_count,)*d)
    eye = np.eye(indices.size)
    parts = [.065*eye]
    for axis in range(d):
        reordered = np.moveaxis(indices,axis,0)
        parts.append(.24*(eye[reordered[1:].ravel()]-eye[reordered[:-1].ravel()]))
    return np.concatenate(parts)/np.sqrt(indices.size)


class Objective:
    def __init__(self, packet, n, method, frames, sigmas, budget):
        self.dim = int(packet['dimension'])
        self.p = packet
        self.nports = N_FIT[self.dim]
        self.method = method
        self.idx = METHODS.index(method)
        self.stale = method == 'background_gls'
        self.frames, self.sigmas = frames, sigmas
        self.budget = budget
        self.model = [em_model(self.dim,n,f) for f in FIT_FREQUENCIES]
        self.prior = regularizer(self.dim)
        self.s0 = perf_counter()
        self.last = None
        self.best = None
        self.trace = []
        self.jac_calls = 0

    def inputs(self, z, fi, jac=None):
        size = self.nports
        z = z[:size,:size]
        if not self.stale:
            return science_inputs(z,self.p['series'],self.p['compensation'][self.idx,fi],
                                  self.p['bridge'],None if jac is None else jac[:,:size,:size])
        ub = np.linalg.inv(self.p['z_background'][fi,:size,:size])
        u = np.linalg.inv(z)
        value = (u-ub)[None]
        return value if jac is None else (value,(-u @ jac[:,:size,:size] @ u)[None])

    def evaluate(self, c):
        if self.last is not None and np.array_equal(c,self.last['x']):
            return self.last
        if perf_counter()-self.s0 > self.budget and self.best is not None:
            raise TimeoutError('common elapsed material optimization budget exhausted')
        started = perf_counter()
        z, fields, physics, prediction, inputs = [], [], [], [], []
        for fi,(operator, phi) in enumerate(self.model):
            alpha = (phi @ c).reshape(operator.grid.shape[:-1])
            dz,e,stats = operator.solve(alpha,tangent=True)
            scale = self.p['scale'][fi]
            zf = self.p['z_background'][fi]+scale[:,None]*dz*scale[None,:]
            z.append(zf)
            fields.append(e)
            physics.append(stats)
            y = self.inputs(zf,fi)
            inputs.append(y)
            prediction.append(predict(self.frames[fi],y,None))
        measured = self.p['background_gls_waves'][:,None] if self.stale else self.p['science'][self.idx]
        wave = np.stack(prediction)
        data = pack((wave-measured)/self.sigmas)
        value = np.r_[data/np.sqrt(len(data)),self.prior @ c]
        state = dict(x=c.copy(),z=np.array(z),wave=wave,inputs=inputs,fields=fields,
                     fun=value,samples=len(data),raw_rms=float(np.linalg.norm(data)/np.sqrt(len(data)/2)))
        self.last = state
        objective = float(np.dot(value,value))
        if self.best is None or objective < self.best['objective']:
            self.best = {key:state[key] for key in ('x','z','wave','raw_rms')}
            self.best['objective'] = objective
        self.trace.append({'residual':[float(x['residual']) for x in physics],
                           'green_rhs':int(sum(x.get('green_rhs',0) for x in physics)),
                           'physics_seconds':float(sum(x['seconds'] for x in physics)),
                           'trial_seconds':perf_counter()-started,'elapsed':perf_counter()-self.s0,
                           'data_rms_sigma':state['raw_rms'],'objective':objective,
                           'accepted_best':objective==self.best['objective']})
        return state

    def fun(self, x):
        return self.evaluate(x)['fun']

    def jac(self, x):
        state = self.evaluate(x)
        self.jac_calls += 1
        rows = []
        for fi,(operator,phi) in enumerate(self.model):
            scale = self.p['scale'][fi]
            dz = operator.derivative(state['fields'][fi],phi)*scale[:,None]*scale[None,:]
            _,jac_y = self.inputs(state['z'][fi],fi,dz)
            _,jac_wave = predict(self.frames[fi],state['inputs'][fi],jac_y)
            rows.append(independent(jac_wave/self.sigmas[fi,:,None,:,:]).transpose(0,2,1))
        array = np.concatenate(rows,axis=0).reshape(-1,len(x))/np.sqrt(state['samples'])
        return np.vstack((array.real,array.imag,self.prior))


def fit_packet(path,n,method,run,max_calls,budget):
    started, begin_cpu = perf_counter(), process_time()
    with np.load(path,allow_pickle=False) as stored:
        p = {key:stored[key] for key in stored.files}
    if 'z_reference' in p or 'held_wave' in p or p['scale'].shape[0] != 2:
        raise ValueError('blind fitting requires a two-frequency legal observation packet')
    i = METHODS.index(method)
    frames, reports = [], []
    if method == 'background_gls':
        sigmas = np.full((2,1,1,1),float(p['stale_sigma']))
        frames = [Chart.from_matrix(m) for m in p['background_map']]
    else:
        std = p['precise_sigma'][i]
        sigmas = np.broadcast_to(std[5:,None,None],(2,3,1,1))
        for anchors,base in zip(p['target_anchors'][i],p['background_map']):
            fr,rep = calibrate(p['ideal_loads'],p['actual_loads'],anchors,std[0],Chart.from_matrix(base))
            frames.append(fr)
            reports.append(rep)
    calibration_seconds = perf_counter()-started
    obj = Objective(p,n,method,frames,sigmas,budget)
    x0 = np.full(obj.prior.shape[1],.10)
    check_jac = None
    verification_seconds = 0.
    if path.stem.endswith('__nominal') and int(p['index'])==0 and method=='uncompensated':
        scheck = perf_counter()
        vector = np.random.default_rng(20261208).normal(size=len(x0))
        vector /= np.linalg.norm(vector)
        jv = obj.jac(x0) @ vector
        h = 1e-4
        nd = (obj.fun(x0+h*vector)-obj.fun(x0-h*vector))/(2*h)
        check_jac = float(np.linalg.norm(jv-nd)/np.linalg.norm(nd))
        if check_jac>2e-4:
            raise ArithmeticError(f'reciprocal circuit tangent check failed: {check_jac:.4g}')
        obj.trace = []
        obj.best = obj.last = None
        obj.jac_calls = 0
        obj.s0 = perf_counter()
        verification_seconds = perf_counter()-scheck
    stop, status = 'unclassified', None
    try:
        result = least_squares(obj.fun,x0,jac=obj.jac,bounds=(0.,ALPHA_MAX),max_nfev=max_calls,
                               x_scale=1.,gtol=1e-6,ftol=1e-5,xtol=1e-5,method='trf',tr_solver='exact')
        stop, status = result.message,int(result.status)
    except (TimeoutError,np.linalg.LinAlgError,RuntimeError) as exc:
        stop = str(exc)
        if obj.best is None:
            raise
    best = obj.best
    if best is None:
        raise ArithmeticError('no finite material trial was obtained')
    output = run/'fit'/f'n{n}_{method}'
    output.mkdir(parents=True,exist_ok=True)
    file = output/f'{path.stem}.npz'
    temp = file.with_suffix('.part.npz')
    report = {'id':path.stem,'dimension':int(p['dimension']),'index':int(p['index']),
              'condition':str(p['condition']),'grid':n,'method':method,'calibration_seconds':calibration_seconds,
              'elapsed_wall_seconds':perf_counter()-started,'elapsed_cpu_seconds':process_time()-begin_cpu,
              'verification_seconds':verification_seconds,'optimization_wall_seconds':perf_counter()-obj.s0,
              'objective':best['objective'],'rms_sigma':best['raw_rms'],'trial_calls':len(obj.trace),
              'field_blocks':len(obj.trace)*2,'frobenius_directional_tangent_error':check_jac,
              'tangent_calls':obj.jac_calls,'stop':stop,'status':status,'trace':obj.trace,'calibration':reports}
    np.savez_compressed(temp,coefficients=best['x'],fit_z=best['z'],fit_waves=best['wave'],
                        charts=np.array([c.matrix() for c in frames]),report=json.dumps(report,allow_nan=False))
    temp.replace(file)
    print(f'{path.stem} n{n} {method} {best["raw_rms"]:.2f} sigma in {report["elapsed_wall_seconds"]:.2f} s '
          f'({len(obj.trace)} trials, {stop})',flush=True)
    return report


def run_task(job):
    path,n,method,run,*_=job
    if (run/'fit'/f'n{n}_{method}'/f'{path.stem}.npz').exists():
        return None
    return fit_packet(*job)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--dimension',type=int,choices=(2,3),required=True)
    p.add_argument('--grids',type=int,nargs='+')
    p.add_argument('--methods',choices=METHODS,nargs='+',default=METHODS)
    p.add_argument('--conditions',choices=CONDITIONS,nargs='+',default=CONDITIONS)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-calls',type=int,default=12)
    p.add_argument('--seconds',type=float,default=150.)
    args=p.parse_args()
    paths=[f for f in sorted((args.run/'legal').glob(f'pmad08_d{args.dimension}_*.npz'))
           if f.stem.rsplit('__',1)[-1] in args.conditions]
    if not paths:
        raise FileNotFoundError('no matching acquisition packets in the legal input directory')
    work=[(path,n,method,args.run,args.max_calls,args.seconds) for n in (args.grids or INVERSION[args.dimension])
          for path in paths for method in args.methods]
    if args.workers==1:
        for task in work:
            run_task(task)
    else:
        with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
            for _ in executor.map(run_task,work,chunksize=2):
                pass


if __name__=='__main__':
    main()
