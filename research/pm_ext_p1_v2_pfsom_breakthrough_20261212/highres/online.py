"""Original one-stage comparator and a hook for a fixed or nonlinear material penalty.

The common continuation is evaluated once and fully charged to every branch.
This file has no way to load labels, held data or the original inverse outputs.
"""
from copy import copy
from time import perf_counter, process_time

from common import np
from contract import NC, UPPER, coded, corresponding_real_jac, real_rows, take_upper
from reconstruct import (FAST_CAP, LOW_BANDS, POLISH_CAP, TOLERANCE, regularizer,
                         ledger_sum, original_mvp)
from material_polish import polish
from scipy.optimize import least_squares
from scipy.sparse.linalg import LinearOperator, aslinearoperator


def factors_at(fixture, cache, S, gamma, sigma):
    """Exact parent derivative without assembling dZ and two dense 3-tensors.

    Left and right terminal factors are kept distinct. Reciprocity makes this
    a transpose product, never a conjugate pairing. The derivative formula is
    algebraically the same as Fixture.evaluate(jac=True) + real_jac(ds).
    """
    fields = cache['fields'].reshape(16, -1).astype(np.complex128, copy=False)
    factor = np.linalg.solve(np.eye(16) + cache['impedance'], np.eye(16))
    L = (factor @ fields).reshape(16, 3, -1)
    R = (factor.T @ fields).reshape(16, 3, -1)
    ds = np.einsum('icv,jcv->ijv', L, R, optimize=False)[UPPER]
    ds *= 2*fixture.port_factor*fixture.alpha
    _, H = coded(S, gamma, derivative=True)
    return real_rows(ds), corresponding_real_jac(H)/sigma


class Objective:
    def __init__(self, model, waves, gamma, sigma, device):
        self.model = model
        self.data, self.gamma, self.noise, self.device = waves, gamma, sigma, device
        self.D = regularizer(12)
        self.penalty = self.D
        self.count = self.band = 0
        self.attempts = []
        self.clear()

    def clear(self):
        self.point = self.op = self.factors = self.r = self.scattering = None
        self.cache = [None]*len(self.model)

    def fork(self):
        f = copy(self)
        f.cache, f.attempts = self.cache.copy(), self.attempts.copy()
        f.op = None
        return f

    def prior(self, x):
        P = self.penalty
        return P.residual(x) if hasattr(P, 'residual') else P @ x

    def fun(self, x):
        if self.point is None or not np.array_equal(x, self.point):
            fitted, residuals, defects = [], [], []
            self.count += 1
            for i,f in enumerate(self.model[:self.band]):
                S, _, cache, err = f.evaluate(x, cache=self.cache[i])
                if not np.isfinite(err) or err > 1.e-5:
                    raise ArithmeticError(f'原状态不达标 {err:g}')
                self.cache[i] = cache
                fitted.append(S)
                defects.append(float(err))
                residuals.append(real_rows(take_upper(coded(S, self.gamma[i])-self.data[i]))/self.noise)
            self.scattering = fitted
            self.r = np.concatenate(residuals)
            self.state = max(defects)
            self.point, self.op, self.factors = x.copy(), None, None
            self.attempts.append(dict(bands=self.band, eval=self.count, state=self.state,
                                      wave2=float(self.r @ self.r)/NC))
        prior = np.asarray(self.prior(x)).ravel()
        return np.concatenate((self.r, prior))/np.sqrt(NC)

    def tangent(self, x):
        if self.point is None or not np.array_equal(x, self.point):
            self.fun(x)
        if self.factors is None:
            self.factors = [factors_at(f,self.cache[i],self.scattering[i],self.gamma[i],self.noise)
                            for i,f in enumerate(self.model[:self.band])]
        return self.factors

    def jac(self, x):
        factors = self.tangent(x)
        if self.op is not None:
            return self.op
        P = self.penalty
        D = aslinearoperator(P.jac(x) if hasattr(P, 'jac') else P)
        n = sum(W.shape[0] for _,W in factors)
        scale = np.sqrt(NC)
        if self.device == 'cuda':
            # Use the exact original real factors, in float64. Batched operations
            # replace 2*4 small host GEMVs in each of the inner iterative steps.
            import torch
            B = torch.as_tensor(np.stack([a for a,_ in factors]), device='cuda')
            W = torch.as_tensor(np.stack([w for _,w in factors]), device='cuda')

            def J(v):
                u = torch.as_tensor(np.ascontiguousarray(v), device='cuda')
                return torch.bmm(W, B @ u[:,None]).reshape(-1).cpu().numpy()

            def JT(v):
                u = torch.as_tensor(np.ascontiguousarray(v), device='cuda').reshape(len(B),-1,1)
                a = torch.bmm(W.transpose(1,2), u)
                return torch.bmm(B.transpose(1,2), a).sum(0).reshape(-1).cpu().numpy()
        else:
            def J(v):
                return np.concatenate([w @ (b @ v) for b,w in factors])

            def JT(v):
                return sum(b.T @ (w.T @ part) for (b,w),part in zip(factors, v.reshape(len(factors),-1)))

        def mv(v):
            v = np.asarray(v).ravel()
            return np.concatenate((J(v), D.matvec(v)))/scale

        def rmv(v):
            v = np.asarray(v).ravel()
            return (JT(v[:n]) + D.rmatvec(v[n:]))/scale

        self.op = LinearOperator((n + D.shape[0], x.size), matvec=mv, rmatvec=rmv, dtype=float)
        return self.op


def _trf(obj, x, upper, cap, action):
    return least_squares(obj.fun, x, jac=obj.jac, method='trf', tr_solver='lsmr',
                         tr_options={'maxiter':28, 'atol':1e-5, 'btol':1e-5},
                         bounds=(0.,upper), max_nfev=cap, callback=action, **TOLERANCE)


class Timer:
    """Wall, processor and operator ledger including the entire shared prefix."""
    def __init__(self, obj, prefix=None):
        self.model = obj.model
        self.before = ledger_sum(self.model)
        self.base = prefix or {}
        self.start, self.cpu = perf_counter(), process_time()

    def now(self):
        diff = ledger_sum(self.model) - self.before
        return dict(seconds=self.base.get('seconds', 0.)+perf_counter()-self.start,
                    cpu_seconds=self.base.get('cpu_seconds', 0.)+process_time()-self.cpu,
                    mvp=int(self.base.get('mvp', 0)+original_mvp(self.model, self.before)),
                    direct_solves=int(self.base.get('direct_solves', 0)+diff['direct_factorizations']))


def _accepted(obj, x, timer, upper, label, it):
    assert obj.band == 4
    res = obj.fun(x)
    grad = obj.jac(x).rmatvec(res)
    return dict(stage=label, iteration=it, eval=obj.count, state=obj.state,
                optimality=float(np.linalg.norm(x-np.clip(x-grad,0.,upper), np.inf)),
                objective=float(.5*(res@res)), train_sigma=float(np.linalg.norm(res[:NC])),
                **timer.now())


def _stage(label, answer, timer, obj, **extra):
    return dict(stage=label, status=int(answer.status), stop=str(answer.message), eval=obj.count,
                nfev=int(answer.nfev), **extra, **timer.now())


def continue_common(obj, upper, initial=.025):
    timer = Timer(obj)
    x = np.full(12**3, initial)
    stages, accepted = [], 0
    for bands, cap in LOW_BANDS:
        obj.band = bands
        obj.point = None

        def callback(intermediate_result):
            nonlocal accepted
            accepted += 1
        fit = _trf(obj, x, upper, cap, callback)
        x = fit.x.copy()
        stages.append(_stage(f'trf{bands}',fit,timer,obj))
    obj.band = 4
    obj.point = None
    first = _accepted(obj,x,timer,upper,'four_band_entry',accepted)
    return x, stages, first


def run_arm(prefix, common, method, upper, make_penalty):
    x0, stages0, first = common
    timer = Timer(prefix, first)
    obj, x, stages = prefix.fork(), x0.copy(), stages0.copy()
    points, fields, diag = [first], [x.copy()], {}
    if method != 'dbim':
        began = perf_counter()
        profile = 'root' if method=='actroot' else method
        obj.penalty, diag = make_penalty(profile, x.copy(), obj.tangent(x), obj.D.copy(), obj.noise)
        diag = dict(diag, penalty_build_seconds=perf_counter()-began)
        # Same audited material with the new penalty. Do not retroactively
        # assign a regularized objective to the earlier entry time.
        diag['entry_penalized'] = _accepted(obj, x, timer, upper, 'new_metric', first['iteration'])
    else:
        obj.op = prefix.op
    it = first['iteration']
    def accept(xn, label):
        nonlocal it
        if np.array_equal(xn, fields[-1]):
            return
        it += 1
        points.append(_accepted(obj, xn, timer, upper, label, it))
        fields.append(xn.copy())

    if method == 'actroot':
        from transfer import active_solve
        terminal, stage = active_solve(obj,x,upper,accept)
        assert np.array_equal(terminal,fields[-1]), '终点须为最后一个已接受的原物理材料'
        event = dict(stage)
        event['stage'] = event.pop('label')
        event.update(timer.now())
        event['eval'] = obj.count
        stages.append(event)
        return dict(points=points,stages=stages,diag=diag,trials=obj.attempts,
                    status=int(stage['status']),stop=str(stage['stop']),**timer.now()),np.array(fields)

    def on_step(intermediate_result):
        accept(intermediate_result.x, 'trf4')

    fit = _trf(obj, x, upper, FAST_CAP, on_step)
    x = fit.x.copy()
    accept(x, 'trf4')
    stages.append(_stage('trf4', fit, timer, obj))
    for j in range(3):
        label = f'polish{j+1}'
        if j:
            obj.clear()
        before = obj.fun(x)
        fit = polish(obj.fun, obj.jac, x, (0.,upper), max_nfev=POLISH_CAP, data_rows=NC,
                     callback=lambda xn, detail: accept(xn,label), **TOLERANCE)
        assert fit.cost <= .5*(before @ before)*(1+1.e-8)
        x = fit.x.copy()
        assert np.array_equal(x, fields[-1])
        stages.append(_stage(label, fit, timer, obj, jmv=fit.j_matvecs, jtmv=fit.jt_matvecs,
                             rejects=sum(not row['accepted'] for row in fit.history)))
        if fit.status > 0:
            break
    return dict(points=points, stages=stages, diag=diag, trials=obj.attempts,
                status=int(fit.status), stop=str(fit.message), **timer.now()), np.array(fields)
