"""Uniform higher-precision continuation of failed P7-v2 open-domain endpoints.

Training data only. Leave the first-pass predictions and audit intact.
All terminal conditions use the original undamped model certificate.
"""
import argparse
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
from types import MethodType

import numpy as np
from scipy.fft import fftn

from study import W, SOURCE, load, write_npz, write_json
import converge as cv
import simd
from contract import FIT_FREQS, FREQUENCIES, held_probe_response, load_states, coded
from physics import Fixture
from reconstruct import ledger_sum

STATE_TOL = 7.e-9
MARGIN = .95


def needed(result, check):
    return not (bool(result['converged']) and bool(check['audit_ok']) and bool(check['converged']))


class _Accurate(Fixture):
    """Mixed-precision iterative refinement against the same sampled stencil."""

    def __init__(self, freq, fast):
        super().__init__(12, freq)
        self.kernel128 = fftn(self._stencil.astype(np.complex128), axes=(-3,-2,-1), workers=1)
        self._apply_green = MethodType(simd.fast if fast else simd.source, self)
        self.bnorm = np.linalg.norm(self._B128_t, axis=1)

    def evaluate(self, x, jac=False, *, cache=None):
        E = (cache['fields'] if cache is not None else self._B128).copy()
        chi = (self.alpha*x).reshape((1,1)+self.shape)
        chi32 = chi.astype(np.complex64)
        self.ledger['forward_solve_rhs'] += len(E)
        for rep in range(5):
            polarization = chi*E
            residual = self._B128 - E + simd.source(self, polarization, kernel=self.kernel128)
            rel = np.linalg.norm(residual.reshape(self.ports,-1), axis=1)/self.bnorm
            if not np.isfinite(rel).all():
                raise ArithmeticError("Nonfinite high-precision VIE defect")
            pending = np.flatnonzero(rel>STATE_TOL)
            if len(pending)==0:
                break
            if rep == 4:
                raise ArithmeticError(f"Residual correction failed at {self.freq}, {max(rel)}")
            scale = rel[pending,None,None,None,None]
            rhs = (residual[pending]/scale).astype(np.complex64)
            delta, _ = self._solve_batch(chi32,rhs,None,self._apply_green)
            E[pending] += delta*scale
            self.ledger['corrector_rhs'] += len(pending)
        # On a reciprocal stencil the omitted reaction is quadratic in the
        # state error. Use a bilinear transpose, never a conjugate transpose.
        pol = polarization.reshape(self.ports,-1)
        err = residual.reshape(self.ports,-1)
        Z = self._Z0 + self.port_factor*((self._B128_t + err) @ pol.T)
        dZ = None
        if jac:
            field = E.reshape(self.ports,3,self.voxels)
            dZ = self.port_factor*self.alpha*np.einsum('rcv,scv->rsv',field,field,optimize=True)
        S,dS = self._terminal(Z,dZ)
        return S,dS,dict(fields=E,pol=pol,Z=Z,S=S,defect=float(max(rel))),float(max(rel))


@lru_cache(None)
def _models(fast):
    if fast:
        simd.operation()
    active = tuple(_Accurate(f,fast) for f in FREQUENCIES)
    probes = tuple(Fixture(12,f,held=True) for f in FIT_FREQS)
    return active,probes


def _pred(problem, x, models, probes, packet):
    # Read open-circuit H1 probes directly from the stored polarizations.
    # H2 still requires a new full-wave solve. The separate audit uses all
    # 18 RHS from scratch at all five frequencies.
    h1, s_fit, train, defects = [], [], [], []
    for j,(m,f,c) in enumerate(zip(probes,FIT_FREQS,problem.cache)):
        rows = m._Z0[16:,:16] + m.port_factor*(m._B128_t[16:] @ c['pol'].T)
        s = np.zeros((18,18),complex)
        s[:16,:16] = c['S']
        s[16:,:16] = rows @ np.linalg.solve(np.eye(16)+c['Z'],np.eye(16))
        h1.append(held_probe_response(s, load_states(packet['input_held'],f)))
        s_fit.append(c['S'])
        train.append(coded(c['S'],problem.gamma[j]))
        defects.append(c['defect'])
    s,_,_,defect = models[-1].evaluate(x)
    h2 = coded(s, load_states(packet['input_held'], FREQUENCIES[-1]))
    return dict(h1=np.stack(h1), h2=h2, s_fit=np.stack(s_fit), train_pred=np.stack(train),
                prediction_resid=max(defects+[defect]))


def _margin(cert):
    return (cert['converged'] and cert['model_step']<=MARGIN*cv.TOL_STEP
            and cert['model_drop_bound']<=MARGIN*cv.TOL_DROP and cert['kkt']<=MARGIN*cv.TOL_KKT)


def refine(codes, y, sigma, held_codes, result, max_trials=80):
    """Return a new complete prediction dict. Call cv.audit on this result separately."""
    ts,cs = perf_counter(),process_time()
    if int(max_trials)!=max_trials or max_trials<1:
        raise ValueError('A positive integer trial budget is required')
    old = dict(result)
    packet = cv._input(codes,y,sigma,held_codes)
    cv._packet_matches(packet,old)
    fast = os.environ.get('P7_SIMD','0')=='1'
    models, probes = _models(fast)
    before = ledger_sum(models)
    problem = cv._Problem(packet,models[:4])
    problem.bands(4)
    x = np.asarray(old['x'],float).ravel().copy()
    if not np.isfinite(x).all() or x.shape!=(cv.P,) or x.min()<cv.LO or x.max()>cv.HI:
        raise ValueError("Invalid previous material")
    segment = int(old['segments'])+1
    trace = {k:[] for k in cv._TRACE}
    history = []
    t0,c0 = perf_counter(),process_time()
    state = problem.accept(problem.evaluate(x))
    initial = cv._certificate(state)
    initial_cost = state['cost']
    mu = .03
    step,drop = float(old['step']),float(old['rel_drop'])
    accepted = rejects = 0
    reason = 'segment_limit'
    attempts = 0
    old_trials = int(old['four_trials'])
    xref,x40 = old['x_ref'].copy(),old['x40'].copy()

    def record(s,entry,ok,length=0.,relative=0.,ratio=0.,damping=0.,it=0,exact=True):
        scaled,raw = cv._kkt(s) if ok else (0.,0.)
        row = (4,segment,ok,entry,s['cost'],s['data'],s['prior'],s['defect'],length,relative,
               ratio,damping,it,exact,scaled,raw,perf_counter()-t0+float(old['fit_s']),
               ledger_sum(models)['green_apply_rhs']-before['green_apply_rhs']+int(old['fit_mvp']))
        for k,v in zip(cv._TRACE,row):
            trace[k].append(v)

    record(state,True,True)
    cert = initial
    for _ in range(int(max_trials)):
        if _margin(cert) and accepted:
            reason = 'model_certificate'
            break
        g,H = state['g'],state['H']
        p,it,exact = cv._box(H,g,x,mu)
        pred = -p@g - .5*p@(H@p)
        if pred <= 0 or not np.any(p):
            reason = 'no_descent'
            break
        candidate = np.clip(x+p,cv.LO,cv.HI)
        trial = problem.evaluate(candidate)
        attempts += 1
        actual = state['cost']-trial['cost']
        rho = actual/pred
        relative = actual/max(state['cost'],1.e-300)
        length = np.linalg.norm(candidate-x)/max(1.,np.linalg.norm(x))
        ok = rho>.05
        if ok:
            state = problem.accept(trial)
            x = candidate
            accepted += 1
            step,drop = length,relative
            cert = cv._certificate(state)
        record(trial,False,ok,length,relative,rho,mu,it,exact)
        history.append([actual,pred,cert['kkt'],cert['model_step'],cert['model_drop_bound']])
        if old_trials+attempts<=16:
            xref = x.reshape((12,)*3).copy()
        if old_trials+attempts<=40:
            x40 = x.reshape((12,)*3).copy()
        if ok:
            rejects = 0
            mu = max(1.e-10,mu*(.70 if rho>.8 else 1.7 if rho<.50 else 1.))
        else:
            rejects += 1
            mu = max(.001,mu*3.)
        if rejects>=12:
            reason = 'stalled'
            break
    if cert['converged']:
        reason = 'model_certificate'
    t1,c1 = perf_counter(),process_time()
    mid = ledger_sum(models)
    forecast = _pred(problem,x,models,probes,packet)
    tf,cf = perf_counter(),process_time()
    lf,lp = mid-before,ledger_sum(models)-mid
    costs = dict(setup_s=t0-ts,fit_s=t1-t0,predict_s=tf-t1,cpu_s=cf-cs,setup_cpu_s=c0-cs,
                 fit_cpu_s=c1-c0,predict_cpu_s=cf-c1,fit_mvp=lf['green_apply_rhs'],
                 predict_mvp=lp['green_apply_rhs'],fit_rhs=lf['forward_solve_rhs'],
                 predict_rhs=lp['forward_solve_rhs'],fit_batches=lf['green_apply_calls'],
                 predict_batches=lp['green_apply_calls'])
    out = old.copy()
    for key in ('x','objective','stop','converged','nfev','kkt','kkt_raw','model_step',
                'model_drop_bound','segments','max_resid','simd'):
        out['before_'+key] = old[key]
    for key,value in costs.items():
        out[key] = old[key]+value
        out['refine_'+key] = value
    for key,row in trace.items():
        out['trace_'+key] = np.concatenate((old['trace_'+key],np.asarray(row)))
    out.update(forecast)
    out.update(cert)
    for key in ('kkt','kkt_raw','model_step','model_drop_bound'):
        out['refine_initial_'+key] = initial[key]
    out.update(x=x.reshape((12,)*3),x_ref=xref,x40=x40,
               x_ref_trials=min(16,old_trials+attempts),x40_trials=min(40,old_trials+attempts),
               segments=segment,simd=fast,next_mu=mu,nfev=len(out['trace_cost']),
               four_trials=old_trials+attempts,mvp=out['fit_mvp']+out['predict_mvp'],
               stop=reason,step=step,rel_drop=drop,objective=state['cost'],
               max_resid=max(float(old['max_resid']),forecast['prediction_resid'],np.max(trace['resid'])),
               prediction_mvp=lp['green_apply_rhs'],refine_corrector_rhs=lf['corrector_rhs']+lp['corrector_rhs'],
               train_rms_sigma=np.sqrt(2*state['data']*cv.NC/(80*len(codes))),
               state_wave_rel=cv._relative(state['wave'],forecast['train_pred']),
               stage_x=np.concatenate((old['stage_x'],x.reshape(1,12,12,12))),
               stage_bands=np.append(old['stage_bands'],4),stage_s=np.append(old['stage_s'],t1-t0),
               stage_nfev=np.append(old['stage_nfev'],problem.n),
               stage_stop=np.concatenate((old['stage_stop'],[reason])),
               refine_initial_objective=initial_cost,refine_trials=attempts,refine_accepted=accepted,
               refine_max_resid=max(forecast['prediction_resid'],np.max(trace['resid'])),
               refine_margin_ok=_margin(cert),refine_history=np.asarray(history).reshape(-1,5),
               refine_history_fields=np.asarray(['actual','predicted','kkt','model_step','model_drop_bound']))
    return out


def run_case(root, out, name, max_trials=80):
    """Use only an unsealed session's legal inputs and predictions. Never overwrite the originals."""
    from run_open import digest
    root,out = Path(root).resolve(),Path(out).resolve()
    if out == root or Path(name).name != name or name in ('','.','..'):
        raise ValueError('Please specify a separate output directory and valid acquisition name')
    p = root/'pred'/f'{name}.npz'
    q = root/'audit'/f'{name}.npz'
    old = load(p)
    legal = load(root/'legal'/f'{name}.npz')
    with np.load(SOURCE/'legal'/'design.npz') as d:
        args = (legal['codes'],legal['y'],legal['sigma'],d['codes'])
    cv._packet_matches(cv._input(*args),old)
    if q.is_file():
        prior = load(q)
        if str(prior['sha256']) != digest(p):
            raise ValueError('Previous audit does not belong to this material')
    else:
        prior = dict(cv.audit(*args,old),sha256=digest(p))
    write_npz(out/'before_audit'/p.name,**prior)
    if not needed(old,prior):
        return dict(name=name,required=False)
    z = refine(*args,old,max_trials=max_trials)
    path = out/'pred'/p.name
    write_npz(path,**z)
    a = cv.audit(*args,z)
    write_npz(out/'audit'/p.name,sha256=digest(path),**a)
    fields = ('before_objective','before_nfev','before_kkt','before_model_step','before_model_drop_bound',
              'refine_initial_objective','objective','stop','kkt','model_step','model_drop_bound',
              'refine_trials','refine_accepted','refine_max_resid','refine_fit_s','refine_predict_s',
              'refine_setup_s','refine_cpu_s','refine_margin_ok','converged')
    summary = {key:np.asarray(z[key]).item() for key in fields}
    summary.update(name=name,required=True,audit=a,
                   passed=bool(a['audit_ok'] and a['converged'] and z['converged']))
    write_json(out/'summary'/f'{name}.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=W)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--names',nargs='+',required=True)
    parser.add_argument('--max-trials',type=int,default=80)
    options=parser.parse_args()
    for item in options.names:
        print(run_case(options.root,options.out,item,options.max_trials),flush=True)
