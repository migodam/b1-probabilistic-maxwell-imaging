"""Offline acquisition process. Import this module only in the acquisition phase."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np

from contract import (ALL, BATH, C0, EPS0, F_HZ, HELD_R, HELD_S, N_FINE, N_IMAGE, N_SOURCE, N_RECEIVER,
                      RECEIVER_XY, SIDE, SOURCE_XY, VIEW_NAMES, mean_downsample, pole, view, xy_grid)
from fine_forward import FineTM, green


def spectrum(parameters):
    einfty, strength, tau, conductivity = parameters
    return einfty + strength * pole(tau) + 1j * conductivity / (2 * np.pi * F_HZ * EPS0)


def specimen(rng, index, dev):
    a = rng.uniform(.056, .068)
    b = a * rng.uniform(.81, 1.04)
    hole = rng.uniform(.67, .79)
    tilt = rng.uniform(-np.pi, np.pi)
    shift = rng.uniform(-.006, .006, size=2)
    cavity_shift = rng.uniform(-.105, .105, size=2)
    waviness = rng.uniform(.012, .065)
    phase = rng.uniform(-np.pi, np.pi)
    weak_angle = rng.uniform(-np.pi, np.pi)
    weak_center = rng.uniform(.009, .022) * np.array([np.cos(weak_angle), np.sin(weak_angle)])
    weak_center += cavity_shift * np.array([a, b])
    weak_radius = rng.uniform(.010, .018)
    gap_deg = [0, 0, 0, 7, 0, 0, 0, 12][index % 8]
    # High-conductivity and pole-extrapolation cases selected by acquisition stratum.
    hard = index % 4 == 3
    host = np.array([rng.uniform(5.4, 7.1), rng.uniform(2.4, 4.8),
                     rng.uniform(245, 335) if hard else rng.uniform(150, 245),
                     rng.uniform(.48, .60) if hard else rng.uniform(.10, .36)])
    core = np.array([rng.uniform(.28, .75), rng.uniform(.55, 1.45),
                     rng.uniform(39, 58) if hard else rng.uniform(62, 112), rng.uniform(.017, .058)])
    bath_shift = rng.uniform(-.041, .029)
    bath_strength = rng.uniform(.012, .033)
    bath = BATH + bath_shift + bath_strength * pole(46.)
    return {'a': a, 'b': b, 'hole': hole, 'tilt': tilt, 'shift': shift, 'cavity_shift': cavity_shift,
            'waviness': waviness, 'phase': phase, 'weak_center': weak_center, 'weak_radius': weak_radius,
            'gap_deg': gap_deg, 'host': host, 'core': core, 'bath': bath,
            'bath_einf': BATH.real+bath_shift, 'bath_strength': bath_strength, 'hard': hard, 'dev': dev}


def maps(info, n, subsamples=5):
    x, y = xy_grid(n)
    wall = np.zeros_like(x)
    shell = np.zeros_like(x)
    near = np.zeros_like(x)
    core = np.zeros_like(x)
    offset = (np.arange(subsamples) + .5) / subsamples - .5
    a, b, hole = (info[k] for k in ('a', 'b', 'hole'))
    ct, st = np.cos(info['tilt']), np.sin(info['tilt'])
    for dx in offset:
        for dy in offset:
            xd = x - info['shift'][0] + dx * SIDE/n
            yd = y - info['shift'][1] + dy * SIDE/n
            u, v = (ct*xd + st*yd)/a, (-st*xd + ct*yd)/b
            theta = np.arctan2(v, u)
            phase = info['phase']
            waviness = info['waviness']
            outer = np.hypot(u, v) <= 1 + waviness * np.cos(3*theta+phase)
            ic, jc = info['cavity_shift']
            ri = np.hypot(u-ic, v-jc)
            cavity = ri <= hole * (1 + .52*waviness*np.cos(2*theta-phase))
            angle_to_gap = np.angle(np.exp(1j*(theta-phase)))
            gap = np.abs(angle_to_gap) < np.deg2rad(info['gap_deg']/2)
            shell_bin = outer & ~cavity & ~gap
            wc, wc2 = info['weak_center']
            weak_bin = (np.hypot(u*a-wc, (v*b-wc2)*1.08) <= info['weak_radius'])
            weak_bin &= ri <= hole - .028
            shell += shell_bin
            near += cavity & outer
            wall += shell_bin * (1 + .09*np.cos(2*theta+phase) + .055*np.sin(5*theta-.8*phase))
            core += weak_bin
    norm = subsamples**2
    return wall/norm, shell/norm, near/norm, core/norm


def save(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.stem + '.pending.npz')
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def acquire_host(i, shell_info, tags, standard, destination, private, dev):
    rows = []
    qualifications = []
    solver_audits = {}
    wall, shell, cavity, core = maps(shell_info, N_FINE)
    if (core > .5).sum() < 35:
        raise ValueError('Core is undersampled')
    bath = shell_info['bath']
    paths = RECEIVER_XY[:, None, :] - SOURCE_XY
    direct_drift = np.stack([
        green(2*np.pi*f/C0*np.sqrt(e), paths) - green(2*np.pi*f/C0*np.sqrt(BATH), paths)
        for f, e in zip(F_HZ, bath, strict=True)
    ])
    host = spectrum(shell_info['host'])
    core_q = spectrum(shell_info['core'])
    modulated_host = host-shell_info['bath_einf']
    baseline = (bath[:, None, None] * (1-shell) + host[:, None, None] * shell
                + modulated_host[:, None, None] * (wall-shell))
    sharp = baseline + core_q[:, None, None] * core
    provider = FineTM(N_FINE, SIDE, F_HZ, SOURCE_XY, RECEIVER_XY, bath)
    clean_pos, total_pos = provider.forward(sharp, return_fields=True)
    audit_pos = provider.last_audit.copy()
    clean_pos += direct_drift
    if dev:
        n_test = 128
        wall_test, shell_test, _, core_test = maps(shell_info, n_test)
        baseline_test = (bath[:, None, None] * (1-shell_test) + host[:, None, None] * shell_test
                         + modulated_host[:, None, None] * (wall_test-shell_test))
        sharp_test = baseline_test + core_q[:, None, None] * core_test
        alt = FineTM(n_test, SIDE, F_HZ, SOURCE_XY, RECEIVER_XY, bath).forward(sharp_test) + direct_drift
        qualifications.append({'host': i, 'relative_by_band':
                               (np.linalg.norm((alt-clean_pos).reshape(len(ALL), -1), axis=1) /
                                np.linalg.norm(alt.reshape(len(ALL), -1), axis=1)).tolist()})
    for positive, tag in tags:
        if positive:
            eps, clean, field = sharp, clean_pos, total_pos
        else:
            eps = baseline
            clean, field = provider.forward(eps, return_fields=True)
            clean += direct_drift
        rows.append({'id': tag, 'host_index': i, 'positive': positive})
        solver_audits[tag] = audit_pos if positive else provider.last_audit.copy()
        physical = shell_info
        true_parameter = np.stack((
            physical['bath_einf'] - BATH.real + (physical['host'][0]-physical['bath_einf'])*wall
            + positive*physical['core'][0]*core,
            physical['bath_strength']*(1-shell) + physical['host'][1]*wall
            + positive*physical['core'][1]*core,
            physical['host'][3] * wall + positive*physical['core'][3]*core,
        ))
        for name in VIEW_NAMES:
            ns, nr, dose, relative = view(name)
            train_select = np.ix_(ALL, nr, ns)
            held_select = np.ix_(ALL, HELD_R, HELD_S)
            clean_train = dose * clean[train_select]
            clean_held = dose * clean[held_select]
            scale = relative * np.sqrt(np.mean(np.abs(dose*clean_pos[train_select])**2, axis=(1, 2)))
            noise = scale[:, None, None] * standard[train_select]
            held_noise = scale[:, None, None] * standard[held_select]
            train = clean_train + noise
            public_scale = relative * np.sqrt(np.mean(np.abs(train)**2, axis=(1, 2)))
            save(destination / f'{tag}_{name}.npz', train=train, noise_rms=public_scale,
                 source_indices=ns, receiver_indices=nr, dose=dose)
            save(private / f'{tag}_{name}.npz', clean_train=clean_train, clean_held=clean_held,
                 noisy_held=clean_held+held_noise, train_noise=noise, true_noise_rms=scale,
                 empty_drift=dose*direct_drift[train_select])
        navg = N_FINE // N_IMAGE
        held = field[:, :, :, HELD_S].transpose(0, 3, 1, 2)
        save(private / f'{tag}_material.npz', contrast=mean_downsample(eps-BATH, navg),
             parameters=mean_downsample(true_parameter, navg),
             full_eps=eps, shell=mean_downsample(shell, navg), cavity=mean_downsample(cavity, navg),
             core=mean_downsample(core, navg) * positive, core_template=mean_downsample(core, navg),
             bath=bath, bath_einf=physical['bath_einf'], bath_strength=physical['bath_strength'], host_law=physical['host'], core_law=physical['core'],
             gap_degrees=physical['gap_deg'], hard=physical['hard'],
             held_internal=mean_downsample(held, navg), clean_full=clean)
    return rows, qualifications, solver_audits


def run(destination, private, mode, seed, workers):
    start = time.perf_counter()
    dev = mode == 'dev'
    destination.mkdir(parents=True, exist_ok=False)
    private.mkdir(mode=0o700, parents=True, exist_ok=dev)
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(rng.integers(2**62))
    id_rng = np.random.default_rng(rng.integers(2**62))
    npos = 4 if dev else 16
    twins = (0, 1, 3, 5, 10, 15) if not dev else (0, 1, 3)
    tasks = []
    shape = (len(ALL), len(RECEIVER_XY), len(SOURCE_XY))
    for i in range(npos):
        shell_info = specimen(rng, i, dev)
        standard = (noise_rng.standard_normal(shape)+1j*noise_rng.standard_normal(shape))/np.sqrt(2)
        tags = [(positive, f'd2_{id_rng.integers(0, 2**61):016x}')
                for positive in ([True, False] if i in twins else [True])]
        tasks.append((i, shell_info, tags, standard, destination, private, dev))
    bundles = {}
    if workers == 1:
        for task in tasks:
            bundles[task[0]] = acquire_host(*task)
            print(f'{mode} acquisition {len(bundles)}/{npos}, {time.perf_counter()-start:.1f}s', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            submitted = {pool.submit(acquire_host, *task): task[0] for task in tasks}
            for done in as_completed(submitted):
                bundles[submitted[done]] = done.result()
                print(f'{mode} acquisition {len(bundles)}/{npos}, {time.perf_counter()-start:.1f}s', flush=True)
    rows, qualifications, solver_audits = [], [], {}
    for i in range(npos):
        material_rows, grid_qual, solver = bundles[i]
        rows.extend(material_rows)
        qualifications.extend(grid_qual)
        solver_audits.update(solver)
    schedule = [row['id'] for row in rows]
    id_rng.shuffle(schedule)
    (destination / 'schedule.json').write_text(json.dumps(schedule, indent=2)+'\n')
    os.chmod(private, 0o700)
    (private / 'labels.json').write_text(json.dumps(rows, indent=2)+'\n')
    (private / 'acquisition_receipt.json').write_text(json.dumps(
        {'seed': int(seed), 'n_positive': npos, 'n_twin': len(twins), 'independent': npos,
         'fine': N_FINE, 'reverse_order': schedule != [r['id'] for r in rows],
         'qualification_128': qualifications, 'linear_solver': solver_audits, 'wall_s': time.perf_counter()-start}, indent=2)+'\n')
    print(f'{mode} acquisition wrote {len(schedule)} opaque objects', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    parser.add_argument('private', type=Path)
    parser.add_argument('--mode', required=True, choices=('dev', 'blind'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--replay-seed', type=int,
                        help='Recreate an already sealed acquisition with the published seed')
    parser.add_argument('--dev-seed', type=int, default=202612022)
    args = parser.parse_args()
    seed = (args.dev_seed if args.mode == 'dev' else args.replay_seed
            if args.replay_seed is not None else int.from_bytes(os.urandom(16), 'big'))
    run(args.destination, args.private, args.mode, seed, args.workers)
