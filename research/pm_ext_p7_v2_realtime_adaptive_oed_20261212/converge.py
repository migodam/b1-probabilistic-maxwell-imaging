"""P7-v2, 1,728-voxel blind endpoint and independent SciPy audit.

Caller supplies nominal codes, (4,K,4,4) train waves, real-component sigma
(scalar, K, or 4 by K), and the common nominal 24-code holdout geometry.
There are no measurement file reads. See SOLVER_ZH.md for the stopping rule.
"""
from functools import lru_cache
import os
from time import perf_counter, process_time
from types import MethodType

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from study import FIT_FREQS, load_states, coded
from contract import (FREQUENCIES, ACTIVE_UPPER, MATERIAL_BOUNDS, NC,
                      real_jac, corresponding_real_jac)
from physics import Fixture
from reconstruct import regularizer, estimate, ledger_sum
import simd

N, P = 12, 1728
LO, HI = MATERIAL_BOUNDS
M = .15 / NC
WARM_SIGMA = 6.70e-4
TOL_KKT, TOL_STEP, TOL_DROP = 1.e-3, 3.e-3, 1.e-5
assert NC == 1920 and (LO, HI) == (0., 5.5)


def _input(codes, y, sigma, held_codes):
    codes, held_codes, y = map(np.asarray, (codes, held_codes, y))
    k = len(codes)
    if (k not in (8, 12, 16, 24) or codes.shape != (k, 12)
            or held_codes.shape != (24, 12) or y.shape != (4, k, 4, 4)
            or not np.isin(codes, (0, 1, 2)).all() or not np.isin(held_codes, (0, 1, 2)).all()
            or not np.isfinite(y).all()):
        raise ValueError("Expected three-state nominal codes, four train frequencies and 24 held codes")
    sigma = np.broadcast_to(np.asarray(sigma, float), (4, k)).copy()
    if np.any(sigma <= 0.) or not np.isfinite(sigma).all():
        raise ValueError("Expected positive finite real-component noise scales")
    return dict(input_codes=codes.astype(int), input_y=y.copy(), input_sigma=sigma,
                input_held=held_codes.astype(int))


@lru_cache(None)
def _fixture(fast, held):
    # Instance binding keeps the audit independent even in a SIMD worker.
    if fast:
        simd.operation()
    f = FREQUENCIES if held else FIT_FREQS
    models = tuple(Fixture(N, freq, held=held) for freq in f)
    for model in models:
        model._apply_green = MethodType(simd.fast if fast else simd.source, model)
    return models


@lru_cache(None)
def _prior():
    r = regularizer(N)
    return r, (r.T @ r).toarray() / NC


class _Problem:
    def __init__(self, packet, models):
        self.model = models
        self.gamma = np.stack([load_states(packet['input_codes'], f) for f in FIT_FREQS])
        self.y, self.sigma = packet['input_y'], packet['input_sigma']
        self.r, self.h0 = _prior()
        self.cache = [None]*4
        self.n = 0

    def bands(self, b):
        self.b = b
        scale = self.sigma if b == 4 else np.maximum(self.sigma, WARM_SIGMA)
        # contract.coded produces all 10 upper entries of a code consecutively.
        self.w = np.repeat(1./scale, 10, axis=1)/np.sqrt(NC)

    def evaluate(self, x):
        self.n += 1
        caches, J, residual = [], [], []
        waves, defect = [], np.zeros(4)
        for j, m in enumerate(self.model[:self.b]):
            s, ds, cache, error = m.evaluate(x, jac=True, cache=self.cache[j])
            if not np.isfinite(error) or error > 1.e-5:
                raise ArithmeticError(f"VIE residual {error} at frequency {j}")
            caches.append(cache)
            defect[j] = error
            z, network = coded(s, self.gamma[j], derivative=True)
            waves.append(z)
            u, v = ACTIVE_UPPER
            e = (z-self.y[j])[:,u,v].ravel()*self.w[j]
            residual.extend((e.real, e.imag))
            # Real parameter tangent in the reciprocal coordinates of the parent.
            J.append(corresponding_real_jac(network*self.w[j,:,None]) @ real_jac(ds))
        r = np.concatenate(residual)
        penalty = self.r @ x / np.sqrt(NC)
        data, prior = .5*(r@r), .5*(penalty@penalty)
        cost = data + prior
        if not np.isfinite(cost):
            raise ArithmeticError("Non-finite objective")
        return dict(cache=caches, J=J, r=r, x=x, cost=cost, data=data, prior=prior,
                    wave=np.asarray(waves), defect=defect)

    def accept(self, state):
        self.cache[:self.b] = state.pop('cache')
        J = np.concatenate(state.pop('J'))
        state['H'] = J.T@J + self.h0
        state['g'] = J.T@state.pop('r') + self.h0 @ state['x']
        return state


def _box(H, g, x, mu, limit=16):
    """Primal/dual active-set QP. Keep feasible descent even on cycling."""
    A = H if not mu else H.copy()
    if mu:
        A[np.diag_indices_from(A)] += mu
    active = (x >= HI-1.e-11).astype(np.int8) - (x <= 1.e-11).astype(np.int8)
    best, dp = 0., np.zeros_like(x)
    for it in range(1,limit+1):
        free = active == 0
        w = np.flatnonzero(free)
        p = np.where(active < 0, LO-x, np.where(active > 0, HI-x, 0.))
        if len(w):
            q = A[w[:,None],w]
            p[w] = cho_solve(cho_factor(q.T, lower=True, overwrite_a=True, check_finite=False),
                             (-g - A@p)[w], check_finite=False)
        d, z = g + A@p, x+p
        blocked = free & ((z<LO-1.e-11) | (z>HI+1.e-11))
        release = ((active<0) & (d < -1.e-11)) | ((active>0) & (d > 1.e-11))
        p = np.clip(z, LO, HI)-x
        if not blocked.any() and not release.any():
            return p, it, True
        if it > 1 or not blocked.any():
            active[release] = 0
        active[blocked & (z<LO)] = -1
        active[blocked & (z>HI)] = 1
        decrease = -p@g - .5*p@(A@p)
        if decrease > best:
            best, dp = decrease, p
    if best == 0.:
        # Descent along a projected diagonal step, with exact 1-D minimization.
        dp = np.clip(x-g/np.diag(A), LO, HI)-x
        dp *= np.clip(-g@dp/max(dp@(A@dp),1.e-300), 0., 1.)
    return dp, limit, False


def _kkt(state):
    g, x = state['g'], state['x']
    pg = np.max(abs(x-np.clip(x-g, LO, HI)))
    dpg = np.max(abs(x-np.clip(x-g/np.diag(state['H']), LO, HI)))
    return float(dpg/max(1.,np.max(abs(x)))), float(pg)


def _certificate(state):
    x, H, g = state['x'], state['H'], state['g']
    scaled, raw = _kkt(state)
    p, it, exact = _box(H, g, x, 0., limit=32)
    # For z=x+p, q(z+d) >= q(z) + <q'(z),d> + M ||d||²/2, for feasible z+d.
    Hp = H@p
    grad = g+Hp
    z = x+p
    d = np.clip(z-grad/M, LO, HI)-z
    gap = max(0., -grad@d - .5*M*(d@d))
    bound = max(0., -p@g - .5*p@Hp + gap)/max(1.e-300, state['cost'])
    step = np.linalg.norm(p)/max(1.,np.linalg.norm(x))
    ok = (scaled <= TOL_KKT and step <= TOL_STEP and bound <= TOL_DROP
          and np.max(state['defect']) <= 1.e-5)
    return dict(kkt=scaled, kkt_raw=raw, model_step=float(step), model_drop_bound=float(bound),
                qp_gap=float(gap), qp_exact=bool(exact), qp_iters=it, converged=bool(ok))


def _packet_matches(data, old):
    if any(not np.array_equal(old[k], v) for k,v in data.items()):
        raise ValueError("Different acquisition, nominal holdout, or sigma passed to resume/audit")


def _prediction(x, held, data):
    gamma = np.stack([load_states(data['input_held'], f) for f in FREQUENCIES])
    s, h1, h2, res, _, mvp = estimate(x, held, gamma)
    train = np.stack([coded(si, load_states(data['input_codes'], f)) for si,f in zip(s,FIT_FREQS)])
    return dict(h1=h1, h2=h2, train_pred=train, s_fit=s,
                prediction_resid=float(res), prediction_mvp=int(mvp))


def _relative(a,b):
    return float(np.linalg.norm(a-b)/max(1.e-300,np.linalg.norm(b)))


# All rejected trials and all restart evaluations count. Traces also mark
# stage entries, which have no previous step or reduction.
_TRACE = ('bands','segment','accepted','entry','cost','data','prior','resid','step',
          'rel_drop','rho','mu','qp_iters','qp_exact','kkt','kkt_raw','wall_s','mvp')


def fit(codes, y, sigma, held_codes, *, resume=None, max_trials=100):
    """Solve a fresh session, or continue an entire previous result mapping.

    max_trials limits this segment's four-band attempts. A limit is never a
    convergence condition. Every return contains held predictions and can be
    serialized directly with numpy.savez. All costs include previous segments.
    """
    ts, cs = perf_counter(), process_time()
    if int(max_trials) != max_trials or max_trials < 1:
        raise ValueError("Expected a positive segment size")
    data = _input(codes,y,sigma,held_codes)
    fast = os.environ.get("P7_SIMD","0") == "1"
    old = {} if resume is None else dict(resume)
    if old:
        _packet_matches(data, old)
        if bool(old['converged']):
            return old
        if bool(old['simd']) != fast:
            raise ValueError("Resume with the same convolution backend")
    models, held = _fixture(fast,False), _fixture(fast,True)
    prior, hp = ledger_sum(models), ledger_sum(held)
    problem = _Problem(data, models)
    t0, c0 = perf_counter(), process_time()
    segment = int(old.get('segments',0))+1
    x = old['x'].ravel().copy() if old else np.full(P,.025)
    xref = old['x_ref'].ravel().copy() if old else x.copy()
    x40 = old['x40'].ravel().copy() if old else x.copy()
    trace = {k:list(old.get('trace_'+k,[])) for k in _TRACE}
    stages = list(old.get('stage_x',[]))
    stage_bands = list(old.get('stage_bands',[]))
    stage_nfev = list(old.get('stage_nfev',[]))
    stage_s = list(old.get('stage_s',[]))
    stage_stop = list(old.get('stage_stop',[]))
    attempts = int(old.get('four_trials',0))
    step, drop = float(old.get('step',0.)), float(old.get('rel_drop',0.))

    def record(state, entry, accepted, step=0., decrease=0., rho=0., mu=0., it=0, exact=True):
        scaled, raw = _kkt(state) if accepted else (0.,0.)
        row = (problem.b,segment,accepted,entry,state['cost'],state['data'],state['prior'],
               state['defect'],step,decrease,rho,mu,it,exact,scaled,raw,
               perf_counter()-t0+float(old.get('fit_s',0.)),
               ledger_sum(models)['green_apply_rhs']-prior['green_apply_rhs']+int(old.get('fit_mvp',0)))
        for key,value in zip(_TRACE,row):
            trace[key].append(value)

    warm = () if old else ((1,7),(2,9))
    for bands, limit in (*warm,(4,int(max_trials))):
        start, ix = perf_counter(), problem.n
        problem.bands(bands)
        state = problem.accept(problem.evaluate(x))
        record(state,True,True)
        mu = float(old['next_mu']) if old else .45*state['cost']/P
        rejects = 0
        reason = 'warm_limit' if bands < 4 else 'segment_limit'
        for _ in range(limit):
            if bands == 4 and _kkt(state)[0] <= TOL_KKT and _certificate(state)['converged']:
                reason = 'model_certificate'
                break
            g, H = state['g'], state['H']
            p, it, exact = _box(H, g, x, mu)
            pred = -p@g-.5*p@(H@p)
            if pred <= 0 or not np.any(p):
                reason = 'no_descent'
                break
            candidate = np.clip(x+p,LO,HI)
            trial = problem.evaluate(candidate)
            actual = state['cost'] - trial['cost']
            ratio = actual/pred
            relative = actual/max(state['cost'],1.e-300)
            length = np.linalg.norm(candidate-x)/max(1.,np.linalg.norm(x))
            ok = ratio > .05
            if ok:
                state = problem.accept(trial)
                x = candidate
                step, drop = length, relative
            record(trial,False,ok,length,relative,ratio,mu,it,exact)
            if bands == 4:
                attempts += 1
                if attempts <= 16:
                    xref = x.copy()
                if attempts <= 40:
                    x40 = x.copy()
            if ok:
                rejects = 0
                mu *= .32 if ratio>.9 else .64 if ratio>.65 else 1.8 if ratio<.30 else 1.
                mu = max(1.e-12,mu)
            else:
                rejects += 1
                mu = max(3.*mu,.1*state['cost']/P,1.e-10)
            if rejects >= 12:
                reason = 'stalled'
                mu = max(1.e-8,.1*state['cost']/P)
                break
            if bands < 4 and ok and length < .002 and relative < 1.e-5:
                reason = 'warm_stationary'
                break
        if bands == 4:
            cert = _certificate(state)
            if cert['converged']:
                reason = 'model_certificate'
        stages.append(x.reshape((N,)*3).copy())
        stage_nfev.append(problem.n-ix)
        stage_s.append(perf_counter()-start)
        stage_stop.append(reason)
        stage_bands.append(bands)
    t1, c1 = perf_counter(), process_time()
    forecast = _prediction(x, held, data)
    state_wave_rel = _relative(state['wave'],forecast['train_pred'])
    tf, cf = perf_counter(), process_time()
    lf, lp = ledger_sum(models)-prior, ledger_sum(held)-hp
    costs = {'setup_s':t0-ts,'fit_s':t1-t0,'predict_s':tf-t1,'cpu_s':cf-cs,
             'setup_cpu_s':c0-cs,'fit_cpu_s':c1-c0,'predict_cpu_s':cf-c1,
             'fit_mvp':lf['green_apply_rhs'],'predict_mvp':lp['green_apply_rhs'],
             'fit_rhs':lf['forward_solve_rhs'],'predict_rhs':lp['forward_solve_rhs'],
             'fit_batches':lf['green_apply_calls'],'predict_batches':lp['green_apply_calls']}
    for k in costs:
        costs[k] += old.get(k,0)
    out = dict(data, **forecast, **cert, **costs)
    out.update({'trace_'+k:np.asarray(v) for k,v in trace.items()})
    out.update(x=x.reshape((N,)*3), x_ref=xref.reshape((N,)*3), x40=x40.reshape((N,)*3),
               x_ref_trials=min(16,attempts), x40_trials=min(40,attempts),
               segments=segment, simd=fast, next_mu=mu, nfev=len(trace['cost']),
               four_trials=attempts, mvp=costs['fit_mvp']+costs['predict_mvp'],
               stop=reason, step=step, rel_drop=drop, objective=state['cost'],
               max_resid=max(float(old.get('max_resid',0.)),forecast['prediction_resid'],
                             float(np.max(out['trace_resid']))),
               train_rms_sigma=np.sqrt(2*state['data']*NC/(80*len(codes))),
               state_wave_rel=state_wave_rel, stage_x=np.asarray(stages),
               stage_bands=np.asarray(stage_bands), stage_nfev=np.asarray(stage_nfev),
               stage_s=np.asarray(stage_s), stage_stop=np.asarray(stage_stop))
    return out


def audit(codes, y, sigma, held_codes, result):
    """Fresh SciPy solve at x, without warm field seeds, SIMD, or holdout labels."""
    tic, cpu = perf_counter(), process_time()
    data = _input(codes,y,sigma,held_codes)
    _packet_matches(data,result)
    x = np.asarray(result['x']).ravel()
    if x.shape != (P,) or not np.isfinite(x).all() or x.min()<LO or x.max()>HI:
        raise ValueError("Invalid endpoint")
    models, held = _fixture(False,False), _fixture(False,True)
    before = ledger_sum((*models,*held))
    problem = _Problem(data,models)
    problem.bands(4)
    state = problem.accept(problem.evaluate(x))
    cert = _certificate(state)
    pred = _prediction(x,held,data)
    delta = ledger_sum((*models,*held))-before
    errors = {k+'_rel':_relative(result[k],pred[k]) for k in ('h1','h2','train_pred','s_fit')}
    errors['train_rel'] = errors.pop('train_pred_rel')
    residual = max(float(max(state['defect'])),pred['prediction_resid'])
    cost_rel = abs(float(result['objective'])-state['cost'])/max(state['cost'],1.e-300)
    ok = residual <= 1.e-5 and max(errors.values()) <= 1.e-5 and cost_rel <= 2.e-4
    return dict(**cert, **errors, max_resid=residual, audit_ok=bool(ok),
                objective=float(state['cost']), objective_rel=float(cost_rel),
                wall_s=perf_counter()-tic, cpu_s=process_time()-cpu,
                mvp=delta['green_apply_rhs'], rhs=delta['forward_solve_rhs'])
