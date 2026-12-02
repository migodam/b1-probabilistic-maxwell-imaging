"""Public-only full-wave distorted-Born fitting; one timed arm per declared contract."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter, label
from scipy.sparse import csr_matrix

from contract import (ALL, ARMS, BATH, DELTA_LIMIT, F_HZ, LOW, N_COEF, N_IMAGE,
                      N_RECEIVER, N_SOURCE, PML, Q_LIMIT, RECEIVER_XY, SCORE_F, SIDE,
                      SIGMA_LIMIT, SOURCE_XY, VIEW_NAMES, basis_matrix, columns, xy_grid)
from nine_point import NinePointTM

LINE_SEARCH = (1.0, .5, .25)
WALL_LOW_FRAC = .30
WALL_HOP_TRAIN_FRAC = .72
REG_L2, REG_GRAD = .00008, .0018
DAMPING_INITIAL, DAMPING_FLOOR = .040, .002


def prior(n):
    ids = np.arange(N_COEF**2).reshape(N_COEF, N_COEF)
    src = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    dst = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    rows = np.tile(np.arange(len(src)), 2)
    gradient = csr_matrix((np.r_[np.ones(len(src)), -np.ones(len(src))],
                           (rows, np.r_[src, dst])), shape=(len(src), N_COEF**2))
    return np.kron(np.eye(n), REG_L2*np.eye(N_COEF**2)/N_COEF**2
                   + REG_GRAD*(gradient.T @ gradient).toarray()/len(src))


def project(coef):
    coef = np.maximum(coef, 0.)
    coef[0] = np.minimum(coef[0], Q_LIMIT/4)
    coef[-1] = np.minimum(coef[-1], SIGMA_LIMIT/.20)
    if coef.shape[0] > 2:
        delta = np.sum(coef[1:-1], axis=0)*3
        coef[1:-1] *= np.minimum(1., DELTA_LIMIT/np.maximum(delta, 1e-30))
        peak = 4*coef[0] + 3*np.sum(coef[1:-1], axis=0)
        coef[:-1] *= np.minimum(1., Q_LIMIT/np.maximum(peak, 1e-30))
    return coef


def make_work():
    return {'factors': 0, 'source_rhs': 0, 'ordinary_transpose_rhs': 0,
            'wave_s': 0., 'jacobian_s': 0., 'linear_s': 0., 'post_s': 0.}


class Problem:
    def __init__(self, wave, data, basis, law):
        self.wave = wave
        self.basis = basis
        self.law = law
        self.cols = columns(law)
        self.y = data['train']
        self.ns = data['source_indices']
        self.nr = data['receiver_indices']
        self.dose = float(data['dose'])
        self.sigma = data['noise_rms']
        self.reg = prior(len(self.cols[0]))
        self.work = make_work()

    def model(self, coef):
        return BATH + (self.basis @ (self.cols @ coef).T).T.reshape(len(ALL), N_IMAGE, N_IMAGE)

    def evaluate(self, coef, bands, derivative, deadline):
        models = self.model(coef)
        gathered = []
        for i in bands:
            if perf_counter() >= deadline:
                return None
            tick = perf_counter()
            data, _, jac = self.wave.solve(i, models[i], source_indices=self.ns,
                                           receiver_indices=self.nr, derivative=derivative)
            self.work['wave_s'] += perf_counter()-tick
            self.work['factors'] += 1
            self.work['source_rhs'] += len(self.ns)
            self.work['ordinary_transpose_rhs'] += derivative * len(self.nr)
            if not np.isfinite(data).all():
                raise ValueError('nonfinite full-wave port data')
            gathered.append((i, data, jac))
        result = [self.dose * data for _, data, _ in gathered]
        residual = np.concatenate([(p-self.y[i]).ravel()/self.sigma[i] for (i, _, _), p in
                                   zip(gathered, result, strict=True)])
        normalizer = np.sqrt(len(residual))
        residual /= normalizer
        reg_value = float(coef.ravel() @ self.reg @ coef.ravel())
        value = float(np.vdot(residual, residual).real) + reg_value
        result = np.stack(result)
        ended = perf_counter()
        if ended >= deadline:
            return None
        evaluation = (value, result, ended, None, None)
        if derivative:
            tick = perf_counter()
            mats = []
            for i, _, jac in gathered:
                mapped = (self.basis.T @ jac.reshape(-1, N_IMAGE**2).T).T
                mats.append(np.hstack([v*mapped for v in self.cols[i]])
                            * (self.dose/(self.sigma[i]*normalizer)))
            mat = np.vstack(mats)
            jac_real = np.vstack((mat.real, mat.imag))
            jac_flat = np.r_[residual.real, residual.imag]
            grad = jac_real.T @ jac_flat + self.reg @ coef.ravel()
            normal = jac_real.T @ jac_real + self.reg
            self.work['jacobian_s'] += perf_counter()-tick
            if perf_counter() >= deadline:
                return None
            evaluation = (value, result, ended, grad, normal)
        return evaluation


def fit(problem, coef, bands, deadline, origin, incumbent=None, shell_soft=None):
    damping = DAMPING_INITIAL
    cache = None
    rejected = 0
    accepted = 0
    loops = 0
    history = []
    best = incumbent
    stopped = 'wall'
    while perf_counter() < deadline:
        old = cache or problem.evaluate(coef, bands, True, deadline)
        if old is None:
            break
        cost, ports, end, grad, normal = old
        if best is None:
            best = (coef.copy(), ports, end)
        at_floor = (coef.ravel() <= 1e-10) & (grad > 0)
        ceiling = np.zeros_like(coef, dtype=bool)
        ceiling[0] = coef[0] >= (Q_LIMIT/4-1e-10)
        ceiling[-1] = coef[-1] >= (SIGMA_LIMIT/.20-1e-10)
        active = ~(at_floor | (ceiling.ravel() & (grad < 0)))
        if not np.any(active):
            stopped = 'projected_gradient_zero'
            break
        tick = perf_counter()
        matrix = normal[np.ix_(active, active)].copy()
        diag = np.diag(normal)
        damp_diag = np.maximum(diag, max(np.mean(diag) * .1, 1e-12))
        matrix.flat[::len(matrix)+1] += damping * damp_diag[active]
        direction = np.zeros(coef.size)
        direction[active] = -solve(matrix, grad[active], assume_a='pos', check_finite=False)
        direction = direction.reshape(coef.shape)
        direction /= max(1., np.max(np.abs(direction)) / .65)
        if shell_soft is not None and loops == 0:
            direction[0, shell_soft] *= .25
        problem.work['linear_s'] += perf_counter()-tick
        if np.max(np.abs(project(coef+direction)-coef)) < 1e-6:
            stopped = 'projected_step_zero'
            break
        moved = False
        for step in LINE_SEARCH:
            trial = project(coef+step*direction)
            new = problem.evaluate(trial, bands, False, deadline)
            if new is None:
                break
            if new[0] < cost-1e-7*max(cost, 1):
                coef = trial
                best = (trial.copy(), new[1], new[2])
                history.append({'wall_s': new[2]-origin, 'objective': new[0], 'step': step,
                                'damping': damping, 'bands': list(bands)})
                damping = max(DAMPING_FLOOR, damping * (.7 if step == 1 else 1.1))
                cache = None
                moved = True
                accepted += 1
                rejected = 0
                break
        loops += 1
        if not moved:
            rejected += 1
            damping = min(damping * 4, 300)
            cache = old
            if rejected >= 5 or damping >= 300:
                stopped = 'line_search_stationary'
                break
    return best, history, {'accepted': accepted, 'attempted': loops, 'stop': stopped}


def find_shell(field):
    image = gaussian_filter(field, .8)
    upper = max(1., .50*np.max(image))
    patches, _ = label(image >= upper)
    count = np.bincount(patches.ravel())
    count[0] = 0
    if count.max() < 16:
        return np.zeros_like(image, dtype=bool)
    return patches == np.argmax(count)


def weak_features(field):
    image = field.real
    wall = find_shell(image)
    gx, gy = xy_grid(N_IMAGE)
    cavity = binary_erosion(binary_fill_holes(wall) & ~wall, iterations=1)
    if cavity.sum() < 12:
        cavity = (gx*gx+gy*gy < .036**2) & ~wall
    if not cavity.any():
        return 0., np.zeros_like(image, dtype=bool), np.array([-1, -1]), 0.
    smoothed = gaussian_filter(image, 1.0)
    prominence = smoothed - gaussian_filter(image, 3.0)
    rr, cc = np.unravel_index(np.argmax(np.where(cavity, prominence, -np.inf)), image.shape)
    contrast = float(max(0, smoothed[rr, cc]-np.median(smoothed[cavity])))
    score = float(min(max(0, prominence[rr, cc]), contrast))
    r, c = np.indices(image.shape)
    detected = (r-rr)**2 + (c-cc)**2 <= (0.015 / (SIDE/N_IMAGE))**2
    return score, detected & cavity, np.array([rr, cc]), contrast


def best_zero(problem):
    coef = np.zeros((len(problem.cols[0]), N_COEF**2))
    # In a homogeneous modeled bath, scattered data vanish by construction.
    return coef, np.zeros_like(problem.y), perf_counter()


def exit_history(history, info):
    return {'updates': history, **info}


def train(wave, data, basis, arm, budget, origin=None):
    origin = perf_counter() if origin is None else origin
    start_cpu = process_time()
    deadline = origin+budget-.16
    law = arm if arm in ('single', 'dual') else ('dual' if arm == 'dual_staged' else 'flat')
    problem = Problem(wave, data, basis, law)
    zero = best_zero(problem)
    pre = np.empty((0, N_IMAGE, N_IMAGE), complex)
    last_frequency_only = np.empty((0, N_IMAGE, N_IMAGE), complex)
    hopping_global_choice = np.empty((0, N_IMAGE, N_IMAGE), complex)
    stages = []
    shell_pixels = 0
    if arm in ('independent', 'hop'):
        coef = zero[0].copy()
        individual_coefs = []
        individual_ports = []
        time_complete = zero[2]
        for i in ALL:
            stop = origin + budget*(i+1)/len(ALL)
            if arm == 'hop':
                stop = origin + budget*WALL_HOP_TRAIN_FRAC*(i+1)/len(ALL)
            best, path, info = fit(problem, coef, (i,), stop, origin,
                                   (zero[0], zero[1][i:i+1], zero[2]) if arm == 'independent' else None)
            stages.append(exit_history(path, info))
            if best is None:
                best = (zero[0], zero[1][i:i+1], zero[2])
            individual_coefs.append(best[0])
            individual_ports.append(best[1][0])
            time_complete = max(time_complete, best[2])
            if arm == 'hop':
                coef = best[0]
        pre = np.stack([problem.model(x)[i]-BATH for i, x in enumerate(individual_coefs)])
        if arm == 'independent':
            q = pre
            chosen = np.stack(individual_coefs)
            fitted = np.stack(individual_ports)
        else:
            # Keep the traditional latest native-frequency endpoint. The full-band
            # forward replay pays for audit and captures the latest eligible endpoint.
            chosen, fitted, time_complete = zero
            global_choice = zero[0]
            global_value = np.mean(np.abs(problem.y/problem.sigma[:, None, None])**2)
            conventional_done = False
            for attempt in (len(ALL)-1, len(ALL)-2):
                check = problem.evaluate(individual_coefs[attempt], ALL, False, deadline)
                if check is not None and not conventional_done:
                    chosen, fitted, time_complete = individual_coefs[attempt], check[1], check[2]
                    conventional_done = True
                if check is not None and check[0] < global_value:
                    global_value = check[0]
                    global_choice = individual_coefs[attempt]
                stages.append({'all_band_hop_prefix': attempt, 'complete': check is not None,
                               'weighted_objective': check[0] if check else None})
            q = problem.model(chosen)-BATH
            last_frequency_only = problem.model(individual_coefs[-1])-BATH
            hopping_global_choice = problem.model(global_choice)-BATH
    else:
        shell_soft = None
        initial = zero[0]
        if arm == 'dual_staged':
            first, path, info = fit(problem, zero[0], LOW, origin+budget*WALL_LOW_FRAC, origin,
                                    (zero[0], zero[1][list(LOW)], zero[2]))
            stages.append(exit_history(path, info))
            pre = problem.model(first[0])-BATH
            initial = first[0]
            shell = find_shell(pre[LOW[0]].real)
            shell_pixels = int(shell.sum())
            shell_soft = np.asarray(problem.basis.T @ shell.ravel()).ravel() > 1.
        if arm == 'dual_staged':
            check = problem.evaluate(initial, ALL, False, deadline)
            if check is not None and check[0] < np.mean(np.abs(problem.y/problem.sigma[:, None, None])**2):
                incumbent = (initial, check[1], check[2])
            else:
                incumbent = zero
                initial = zero[0]
        else:
            incumbent = zero
        best, path, info = fit(problem, initial, ALL, deadline, origin,
                               incumbent=incumbent, shell_soft=shell_soft)
        stages.append(exit_history(path, info))
        chosen, fitted, time_complete = best
        q = problem.model(chosen)-BATH
    tick = perf_counter()
    score, detect, center, contrast = weak_features(q[SCORE_F])
    params = np.empty((0, N_IMAGE, N_IMAGE))
    if arm not in ('independent', 'hop', 'flat'):
        physical = chosen.copy()
        rough = np.stack((physical[0]*4, np.sum(physical[1:-1], axis=0)*3, physical[-1]*.20))
        params = (basis @ rough.T).T.reshape(3, N_IMAGE, N_IMAGE)
    problem.work['post_s'] += perf_counter()-tick
    elapsed = perf_counter()-origin
    receipt = {**problem.work, 'wall_s': elapsed, 'cpu_s': process_time()-start_cpu,
               'budget_s': budget, 'candidate_s': time_complete-origin,
               'overrun_s': max(0, elapsed-budget), 'shell_soft_pixels': shell_pixels,
               'stages': stages, 'threshold_blind_score': score}
    return {'contrast': q, 'params': params, 'train_prediction': fitted, 'precontrast': pre,
            'hop_traditional_endpoint': last_frequency_only, 'hop_global_choice':hopping_global_choice,
            'candidate_mask': detect, 'candidate_center': center, 'candidate_contrast': contrast,
            'score': score, 'receipt': json.dumps(receipt)}


def save(path, mapping):
    temp = path.with_name(path.stem+'.pending.npz')
    np.savez_compressed(temp, **mapping)
    os.replace(temp, path)


def run(observations, output, budget, worker, workers, arms, object_limit):
    enter = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    rows = json.loads((observations/'schedule.json').read_text())
    wave = NinePointTM(N_IMAGE, SIDE, F_HZ, SOURCE_XY[:N_SOURCE], RECEIVER_XY[:N_RECEIVER], BATH, **PML)
    basis = basis_matrix()
    for i in ALL:
        wave._geometry(i)
    init_s = perf_counter()-enter
    print(f'public-only worker {worker}, setup {init_s:.3f}s, budget {budget:.2f}s', flush=True)
    observation_jobs = [(i, tag, j, name) for i, tag in enumerate(rows[:object_limit])
                    for j, name in enumerate(VIEW_NAMES)]
    tasks = []
    for i, tag, j, name in observation_jobs:
        if ((4*i+j+i//workers) % workers) != worker:
            continue
        phase = (i+2*j) % len(arms)
        tasks.extend((i, tag, name, arm) for arm in arms[phase:]+arms[:phase])
    for i, tag, name, arm in tasks:
        path = output/f'{tag}_{name}_{arm}.npz'
        if path.exists():
            continue
        tick = perf_counter()
        with np.load(observations/f'{tag}_{name}.npz', allow_pickle=False) as record:
            data = {name: record[name] for name in
                    ('train', 'noise_rms', 'source_indices', 'receiver_indices', 'dose')}
        load_s = perf_counter()-tick
        result = train(wave, data, basis, arm, budget, origin=tick)
        receipt = json.loads(result['receipt'])
        receipt.update({'public_input_load_s': load_s, 'shared_worker_setup_s': init_s,
                        'worker_task_count': len(tasks), 'worker_index': worker})
        result['receipt'] = json.dumps(receipt)
        serial = perf_counter()
        save(path, result)
        ended = perf_counter()
        with (output/f'emission_{worker}.jsonl').open('a') as receipt_log:
            receipt_log.write(json.dumps({'file': path.name, 'emission_s':ended-serial,
                                          'all_required_wall_s':ended-tick})+'\n')
        print(f'{worker}: public task {i+1}/{len(rows)} {name} {arm} '
              f'{receipt["wall_s"]:.2f}s candidates by {receipt["candidate_s"]:.2f}s '
              f'{receipt["factors"]} factors', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('observations', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--budget', type=float, required=True)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--object-limit', type=int)
    p.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    a = p.parse_args()
    run(a.observations, a.output, a.budget, a.worker, a.workers, a.arms, a.object_limit)
