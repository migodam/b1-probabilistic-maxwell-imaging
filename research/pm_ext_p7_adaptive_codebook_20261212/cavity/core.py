"""CL-APM in the original 6^3/12^3 closed PEC cavity. This module uses no target archive."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import sys
from time import perf_counter, process_time
import json
import numpy as np
from scipy.linalg import cholesky, solve_triangular

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "research" / "port_maxwell_highq_parasitic_20261209"
OLD = ROOT / "research" / "port_maxwell_parasitic_ceiling_break_20261209"
SOURCE = ROOT / ".artifacts" / BASE.name / "closed_modal"
WORK = ROOT / ".artifacts" / HERE.parent.name / "cavity"
sys.path.insert(0, str(BASE))
sys.dont_write_bytecode = True
from window import make_model, EmptyCalibratedModel, hardware_loads, ACTIVE
from network import load_transfer, upper, load, z_to_s
from inverse import native, _material_problem
from threadpoolctl import threadpool_limits
from design import time_budget
THREADS = threadpool_limits(limits=1)
ACTIVE4 = ACTIVE[4]
SEED = 26121207
N = 544
SLOTS = ((24,12), (16,12), (12,12), (16,8), (12,6))
ARMS = ('random','empty','cl','oracle')
SNRS = (70,80)
ROUND_S = .90
UP = np.triu_indices(4)
PAIR = np.triu_indices(12)
SUB = PAIR[0] != PAIR[1]
ACTIVE_SWEEPS = 4

def candidate_codes(exclude):
    """Draw a distinct ternary pool, excluding the prescribed held-out patterns."""
    rng = np.random.default_rng(SEED)
    banned = {tuple(row) for row in exclude}
    rows = []
    for code in rng.permutation(3**8):
        x = tuple(code // (3**np.arange(8)) % 3)
        if x not in banned:
            rows.append(x)
        if len(rows) == N:
            break
    return np.asarray(rows)


def build_model(contract, legal):
    m = make_model(contract['geometry'], geometry_config=contract['geometry_config'])
    np.testing.assert_allclose(m.forward(np.zeros(216))[0], legal['z_empty_coarse'], atol=1e-12)
    return EmptyCalibratedModel(m, legal['z_empty_fine'] - legal['z_empty_coarse'])


class Verified:
    """Single-state cache. Audit all states, including rejected trials."""
    def __init__(self, model):
        self.model = model
        self.shape = model.shape
        self.ports = model.ports
        self.x = self.value = None
        self.calls = 0
        self.max_residual = 0.
        self.max_reciprocity = 0.

    def forward(self, x, jac=False):
        x = np.asarray(x).reshape(-1)
        if not np.array_equal(x, self.x):
            z, j = self.model.model.forward(x, jac=True, audit=True)
            self.calls += 1
            audit = self.model.model.last_audit
            r = audit['relative_state_residual']
            e = audit['relative_reciprocity_error']
            if r >= 1e-9 or e >= 1e-9 or not np.isfinite(r + e):
                raise ArithmeticError(f'Unverified full-wave state {r} {e}')
            self.max_residual = max(self.max_residual, r)
            self.max_reciprocity = max(self.max_reciprocity, e)
            self.x, self.value = x.copy(), (z + self.model.offset, j)
        return self.value if jac else (self.value[0], None)


def prior(m):
    reg = _material_problem(m,.12,(0.,4.),.75,.55)[-1]
    return reg.T @ reg


def transfer_jac(s, ds, gamma):
    """Exact dF/dx via dF/dS times dS/dx. Output per code, per real component, per voxel."""
    L = load_transfer(s, ACTIVE4, gamma)
    a, b = PAIR
    i, j = UP
    # C x 10 x 78, using a bilinear transpose, including both off-diagonal terms.
    LT = L.transpose(0, 2, 1)
    mult = LT[:, i, :][:, :, a] * LT[:, j, :][:, :, b]
    mult += (LT[:, j, :][:, :, a] * LT[:, i, :][:, :, b]) * SUB
    flat = np.ascontiguousarray(mult).reshape(-1, len(a)) @ ds[PAIR]
    J = flat.reshape(len(gamma), len(i), -1)
    return np.concatenate((J.real, J.imag), axis=1)


def greedy(J, P0, chosen, count):
    """Fixed-anchor greedy on the complete real material precision."""
    chosen = list(chosen)
    obs = J[chosen].reshape(len(chosen)*20, -1) if chosen else np.empty((0, J.shape[-1]))
    P = P0 + obs.T @ obs
    gains = []
    for _ in range(count):
        factor = cholesky(P, lower=True, check_finite=False)
        JJ = J.reshape(-1, J.shape[-1])
        whitened = solve_triangular(factor, JJ.T, lower=True, check_finite=False).T.reshape(J.shape)
        G = whitened @ whitened.transpose(0,2,1)
        G[:, np.arange(20), np.arange(20)] += 1
        d = np.linalg.cholesky(G).diagonal(axis1=1,axis2=2)
        gain = 2 * np.log(d).sum(1)
        gain[chosen] = -np.inf
        i = int(np.argmax(gain))
        gains.append(float(gain[i]))
        chosen.append(i)
        P += J[i].T @ J[i]
    return chosen, gains


def step(model, P0, gamma, chosen, y, sigma, x):
    """Only previously acquired measurements enter this decision."""
    cpu = process_time()
    t = perf_counter()
    state = Verified(model)
    fit = native(state, ACTIVE4, gamma[chosen], y, sigma=sigma,
                 x0=x, bounds=(0.,4.), prior=.75, smooth_prior=.55, max_nfev=ACTIVE_SWEEPS)
    at = perf_counter()
    s, ds = z_to_s(*state.forward(fit['x'], jac=True))
    n_calls = state.calls
    tj = perf_counter()
    J = transfer_jac(s, ds, gamma)
    J /= sigma
    tg = perf_counter()
    next_codes, gains = greedy(J, P0, chosen, 4)
    if state.calls != n_calls:
        raise RuntimeError("additional solve during ranking")
    details = dict(obs=len(chosen), nfev=fit['nfev'], calls=n_calls, candidate_solves=0,
                   max_residual=state.max_residual, max_reciprocity=state.max_reciprocity,
                   step_stop=fit['stop'], fit_s=at-t, tangent_s=tj-at, jac_all_s=tg-tj,
                   greedy_s=perf_counter()-tg, first_gain=gains[0], last_gain=gains[-1],
                   gain=sum(gains), available=len(J)-len(chosen), total_candidates=len(J),
                   next_codes=' '.join(map(str,next_codes[-4:])), mse=fit['data_sse']/(20*len(chosen)))
    details['cpu_s'] = process_time()-cpu
    details['wall_s'] = perf_counter()-t
    return next_codes, fit['x'], details

def schedule(k, budget_s, snr, arm, floor):
    paid = (k-8)//4 * ROUND_S if arm in ('cl','empty_pad') else 0.
    ref = time_budget(4,k,snr)
    overhead = ref['blank_s'] + ref['switch_s'] + ref['source_s']
    dwell = (budget_s - overhead - paid) / (4*k)
    assert dwell > 0
    thermal = ref['thermal_sigma'] * np.sqrt(ref['dwell_s']/dwell)
    return dict(dwell_s=dwell, overhead_s=overhead, integration_s=4*k*dwell,
                thermal_sigma=thermal, model_sigma=float(floor), sigma=np.hypot(thermal,floor),
                decision_reserved_s=paid)


def write_npz(p, **arrays):
    tmp = p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)


def read(p):
    with np.load(p, allow_pickle=False) as d:
        return {k:d[k] for k in d.files}


def write_json(p, data):
    tmp = p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(p)


def key(target, snr, k, budget, arm):
    return f"{target}__s{snr}__k{k}__t{budget}__{arm}"


def jobs(names):
    for i,target in enumerate(names):
        for snr in SNRS:
            for k,budget in SLOTS:
                for arm in (*ARMS,'empty_pad'):
                    yield i,str(target),snr,k,budget,arm
