"""Create legal acquisition packets and separate sealed truth from new full-wave matrices."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from geometry import FREQUENCIES, NAMES, N_FIT, REFERENCE, SEED
from network import (CONDITIONS, TIME_BUDGET, SWITCH_SECONDS, DRIVE_SECONDS, SIGMA_40MS,
                     Chart, calibrate, choose_compensations, exact_chart, hardware, mixed_bridge,
                     positive_series_root, receiver, scan_schedule, science_inputs, series_delta,
                     standards, sym, wave_noise)
from reference import RUN, reference_directory


def packet_id(dimension, index, condition):
    return f'pmad08_d{dimension}_m{index+1:02d}__{condition}'


def normalize_from_background(empty):
    diagonal = empty.diagonal(axis1=-2, axis2=-1)
    ratio = 1/np.sqrt(diagonal.real)
    reactance = (-1j*diagonal.imag/diagonal.real + .22)[..., :, None]*np.eye(empty.shape[-1])
    return ratio, reactance


def to_reference_plane(impedance, ratio, reactance):
    return sym(ratio[..., :, None] * impedance * ratio[..., None, :] + reactance)


def read_reference(run, d, i):
    ref_dir = reference_directory(run, d, REFERENCE[d])
    z, empty = [], []
    for fi in range(len(FREQUENCIES)):
        with np.load(ref_dir / f'{i:02d}_{fi}.npz', allow_pickle=False) as book:
            z.append(book['z'])
            empty.append(book['zb'])
    return np.array(z), np.array(empty)


def record(run, dim, index, condition, z, empty):
    start = perf_counter()
    n = N_FIT[dim]
    n_full = z.shape[-1]
    ideal, loads = standards(n)
    ratio, tune = normalize_from_background(empty)
    z_normal = to_reference_plane(z, ratio, tune)
    zb_normal = to_reference_plane(empty, ratio, tune)
    seed = [SEED, dim, index]
    curves_seed = np.random.SeedSequence(seed+[5]).generate_state(2)
    actual_series = np.array([.55, 1.65])[:,None,None] * np.diag(np.linspace(.80,1.22,n))
    bridge = mixed_bridge(n)
    _, _, std_long, _ = scan_schedule(n, False)
    _, _, std_short, std_pilot = scan_schedule(n, True)
    std_stale = SIGMA_40MS*np.sqrt(.04*n/(TIME_BUDGET - SWITCH_SECONDS - n*DRIVE_SECONDS))

    measurement = []
    truth = []
    reports, z_estimates = [], []
    background_map = []
    for fi, f in enumerate(FREQUENCIES[:2]):
        noise_rng = np.random.default_rng(np.random.SeedSequence(seed+[fi,7]))
        feed_b, p_b, feed_t, p_t = hardware(n, f, curves_seed, condition)
        zb, zt = zb_normal[fi,:n,:n], z_normal[fi,:n,:n]
        background = exact_chart(zb, feed_b, p_b)
        target = exact_chart(zt, feed_t, p_t)
        nominal = Chart(-np.eye(n), np.sqrt(2)*np.eye(n), np.eye(n)+np.linalg.inv(zb))
        background_std = SIGMA_40MS / np.sqrt(24.)
        background_meas = sym(background.apply(loads)) + background_std * wave_noise(noise_rng,n,5)
        frame_b, report_b = calibrate(ideal, loads, background_meas, background_std, nominal)
        background_map.append(frame_b.matrix())
        recipe_a, report_fixed = choose_compensations(zb, actual_series, loads, frame_b, std_long[0], std_long[5:])

        # First stage sees only the legal prior, five actual loads and one deep loaded raw wave.
        started_pilot = perf_counter()
        pilot_clean = sym(target.apply(loads))
        pilot_waves = pilot_clean + std_pilot*wave_noise(noise_rng,n,5)
        short_frame, report_pilot = calibrate(ideal,loads,pilot_waves,std_pilot,frame_b)
        short_wave = sym(target.apply(series_delta(zt,actual_series[1])+recipe_a[1]))
        short_wave += std_pilot*wave_noise(noise_rng,n)[0]
        error = None
        try:
            z1 = positive_series_root(short_frame.inverse(short_wave)-recipe_a[1],actual_series[1])
            recipe_adapt, report_adapt = choose_compensations(z1,actual_series,loads,short_frame,
                                                              std_short[0],std_short[5:])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            z1 = zb.copy()
            recipe_adapt = recipe_a.copy()
            report_adapt = report_fixed.copy()
            error = str(exc)
        reports.append({'frequency': f, 'background':report_b, 'fixed_design':report_fixed,
                        'pilot_chart':report_pilot, 'adaptive_design':report_adapt,
                        'pilot_fallback':error, 'pilot_wall_seconds':perf_counter()-started_pilot})
        z_estimates.append(z1)

        # Match the random directions across methods, preserving the timing-related noise differences.
        eps_a, eps_s = wave_noise(noise_rng,n,5), wave_noise(noise_rng,n,3)
        scientific = []
        clean = []
        for comp, std in ((np.zeros_like(recipe_a),std_long), (recipe_a,std_long), (recipe_adapt,std_short)):
            source = science_inputs(zt,actual_series,comp,bridge)
            clean_wave = sym(target.apply(source))
            scientific.append(clean_wave + std[5:,None,None]*eps_s)
            clean.append(clean_wave)
        stale_off = sym(target.apply(np.zeros((n,n)))) + std_stale * eps_s[0]
        measurement.append((np.stack([pilot_clean+std_long[0]*eps_a]*2+[pilot_clean+std_short[0]*eps_a]),
                            np.stack(scientific), np.stack((np.zeros_like(recipe_a),recipe_a,recipe_adapt)),
                            background_meas, pilot_waves, short_wave, stale_off))
        truth.append((target.matrix(),np.stack(clean),pilot_clean))

    held_rng = np.random.default_rng(np.random.SeedSequence(seed+[11]))
    hold_clean = receiver(z_normal)
    held = hold_clean + SIGMA_40MS*wave_noise(held_rng,n_full,len(FREQUENCIES))
    ident = packet_id(dim,index,condition)
    legal = run/'legal'
    sealed = run/'sealed'/'observations'
    legal.mkdir(parents=True, exist_ok=True)
    sealed.mkdir(parents=True, exist_ok=True)
    arrays = list(zip(*measurement))
    archives = list(zip(*truth))
    legal_tmp = legal/f'{ident}.part.npz'
    sealed_tmp = sealed/f'{ident}.part.npz'
    np.savez_compressed(legal_tmp, dimension=dim, index=index, condition=condition,
                        z_background=zb_normal[:2], scale=ratio[:2], tune=tune[:2],
                        actual_loads=loads, ideal_loads=ideal, series=actual_series, bridge=bridge,
                        target_anchors=np.stack(arrays[0],axis=1), science=np.stack(arrays[1],axis=1),
                        compensation=np.stack(arrays[2],axis=1), background_waves=np.stack(arrays[3]),
                        pilot_waves=np.stack(arrays[4]), pilot_loaded=np.stack(arrays[5]),
                        background_gls_waves=np.stack(arrays[6]), background_map=background_map,
                        precise_sigma=np.stack([std_long,std_long,std_short]),
                        stale_sigma=std_stale, pilot_sigma=std_pilot,
                        pilot_impedance=z_estimates, reports=json.dumps(reports),
                        capture_seconds=perf_counter()-start)
    np.savez_compressed(sealed_tmp, dimension=dim, index=index, condition=condition, z_reference=z_normal,
                        z_background=zb_normal, scale=ratio, tune=tune, held_wave=held, clean_held_wave=hold_clean,
                        held_sigma=SIGMA_40MS, target_charts=np.stack(archives[0]),
                        clean_science=np.stack(archives[1],axis=1), clean_anchors=np.stack(archives[2]))
    sealed_tmp.replace(sealed/f'{ident}.npz')
    legal_tmp.replace(legal/f'{ident}.npz')
    print(f'{ident} wrote legal and sealed receiver waves in {perf_counter()-start:.2f} s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=RUN)
    p.add_argument('--dimension', type=int, choices=(2,3), required=True)
    p.add_argument('--indices', type=int, nargs='+')
    p.add_argument('--conditions', choices=CONDITIONS, nargs='+', default=CONDITIONS)
    args = p.parse_args()
    d = args.dimension
    for i in args.indices if args.indices is not None else range(len(NAMES[d])):
        z, empty = read_reference(args.run,d,i)
        for condition in args.conditions:
            if not (args.run/'legal'/f'{packet_id(d,i,condition)}.npz').exists():
                record(args.run,d,i,condition,z,empty)


if __name__ == '__main__':
    main()
