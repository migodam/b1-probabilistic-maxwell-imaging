"""Generate raw waves, with independent fit and sealed scoring archives."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import design as spec
from forward import build
from network import cable, load, passive_indices, z_to_s


HERE = Path(__file__).resolve().parent


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))


def save_npz(path, values):
    out = path.with_suffix('.tmp.npz')
    np.savez_compressed(out, **values)
    out.replace(path)


def _session_specs(na):
    for k in spec.K_VALUES:
        yield (f'p{na}_k{k}', k, spec.MAIN_SNR, spec.MAIN_RON, 0., 'fine', True)
    yield (f'p{na}_known', 30, spec.MAIN_SNR, spec.MAIN_RON, 0., 'fine', False)
    yield (f'p{na}_matched', 30, spec.MAIN_SNR, spec.MAIN_RON, 0., 'same', True)
    for ron in (2, 5):
        for loss, snrs in ((0, spec.HARDWARE_SNR), (3, (65, 85, 95)), (6, (65, 85, 95))):
            for snr in snrs:
                yield (f'p{na}_r{ron}_l{loss}_s{snr}', 30, snr, ron, loss, 'fine', True)


def _rms_tensor(model, objects):
    z0, _ = model.forward(np.zeros(model.shape), audit=True)
    audit = {'blank': model.last_audit}
    zs = []
    for i in objects:
        z, _ = model.forward(spec.material(model, i), audit=True)
        audit[str(i)] = model.last_audit
        zs.append(z)
    return z0, np.stack(zs), audit


def _development_noise(scatter_fine, scatter_coarse, active=None, gamma=None):
    if gamma is None:
        delta = scatter_fine - scatter_coarse
    else:
        delta = load(scatter_fine, active, gamma)[0] - load(scatter_coarse, active, gamma)[0]
    return rms(delta) / np.sqrt(2)


def acquire(kind, output):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    models = {label: build(kind, freq, fine=fine, holdout=held)
              for label, freq, fine, held in (
                  ('coarse', spec.FREQUENCY, False, False),
                  ('fine', spec.FREQUENCY, True, False),
                  ('h1', spec.FREQUENCY, True, True),
                  ('h2', spec.H2_FREQUENCY, True, False),
              )}
    base, fine, h1, h2 = (models[key] for key in ('coarse', 'fine', 'h1', 'h2'))
    n = base.ports
    names = spec.NAMES[kind]
    rng = np.random.default_rng(spec.SEED + (0 if kind == 'te' else 100000))
    zc0, zc, ac = _rms_tensor(base, [-1, *range(len(names))])
    zf0, zf, af = _rms_tensor(fine, [-1, *range(len(names))])
    zh10, zh1, ah1 = _rms_tensor(h1, range(len(names)))
    zh20, zh2, ah2 = _rms_tensor(h2, range(len(names)))
    sf0, _ = z_to_s(zf0)
    sc0, _ = z_to_s(zc0)
    sf = z_to_s(zf)[0]
    sc = z_to_s(zc)[0]
    calibrated_dev = z_to_s(zc[0] + zf0 - zc0)[0]
    active4 = np.asarray(spec.ACTIVE[kind][4])
    hold_indices = np.arange(n, n + 2)
    h1_obs = z_to_s(zh1)[0][:, hold_indices[:, None], active4]
    h1_empty = z_to_s(zh10)[0][hold_indices[:, None], active4]

    legal = {'z_empty_coarse': zc0, 'z_empty_fine': zf0, 'axes': np.stack(base.axes),
             'objects': np.asarray([f'pmpc09_{kind}_{i+1:02d}' for i in range(len(names))])}
    sealed = {
        'names': np.asarray(names), 'truth': np.stack([spec.material(base, i) for i in range(len(names))]),
        'truth_fine': np.stack([spec.material(fine, i) for i in range(len(names))]),
        'fine_axes': np.stack(fine.axes), 's_train_clean': sf[1:], 's_same_clean': sc[1:],
        'z_train_clean': zf[1:], 'z_same_clean': zc[1:],
        'zdev_ref': zf[0], 'zdev_coarse': zc[0],
        'z_h1_clean': zh1, 'z_h2_clean': zh2, 'z_h1_empty': zh10, 'z_h2_empty': zh20,
        'h1_clean': h1_obs, 'h1_empty': h1_empty,
        'h1_raw': h1_obs + spec.HOLDOUT_SIGMA*spec.noise(rng, h1_obs.shape),
        'h1_obs_indices': np.stack(np.broadcast_arrays(hold_indices[:, None], active4)),
    }
    conditions = {}
    full_noise = np.stack([spec.wave_noise(rng, 1, n) for _ in names])
    full_floor = _development_noise(sf[0], calibrated_dev)
    for snr in spec.HARDWARE_SNR:
        label = f'full_s{snr}'
        timing = spec.time_budget(n, 1, snr, 'full')
        conditions[label] = dict(timing, type='full', grid='fine', snr=snr, n_active=n, k=1,
                                 model_sigma=full_floor, policy='full')
        legal[f'{label}_raw'] = sf[1:, None] + timing['thermal_sigma']*full_noise
    label = 'full_matched'
    timing = spec.time_budget(n, 1, spec.MAIN_SNR, 'full')
    conditions[label] = dict(timing, type='full', grid='same', snr=spec.MAIN_SNR,
                             n_active=n, k=1, model_sigma=0., policy='full')
    legal[f'{label}_raw'] = sc[1:, None] + timing['thermal_sigma']*full_noise

    for na in (2, 4):
        active = np.asarray(spec.ACTIVE[kind][na])
        prefix = f'p{na}'
        nb = n - na
        codes, blank, held, binary = spec.codebook(base, active, rng)
        legal.update({f'{prefix}_active': active, f'{prefix}_code': codes,
                      f'{prefix}_code_blank': blank, f'{prefix}_code_binary': binary})
        true_drift = rng.uniform(-.052, -.009, (len(names), na)) + 1j*rng.uniform(-.14, .14, (len(names), na))
        tolerance = rng.uniform(.995, 1.005, (len(names), nb, 3, 3))
        sealed[f'{prefix}_cable'] = true_drift
        sealed[f'{prefix}_tolerance'] = tolerance
        raw_noise = np.stack([spec.wave_noise(rng, max(spec.K_VALUES), na) for _ in names])
        blank_noise = np.stack([spec.wave_noise(rng, spec.NB_BLANK, na) for _ in names])

        for label, k, snr, ron, loss, grid, with_tolerance in _session_specs(na):
            target, empty = (sf[1:], sf0) if grid == 'fine' else (sc[1:], sc0)
            timing = spec.time_budget(na, k, snr)
            gamma_nominal = spec.loads(codes[:k], ron=ron, loss=loss)
            gamma_blank = spec.loads(blank, ron=ron, loss=loss)
            data = []
            blank_data = []
            true_target_waves = []
            raw_target_waves = []
            calibration_bias = []
            for i in range(len(names)):
                error = tolerance[i] if with_tolerance else None
                gamma = spec.loads(codes[:k], ron=ron, loss=loss, tolerance=error)
                gamma_b = spec.loads(blank, ron=ron, loss=loss, tolerance=error)
                wave, _ = load(target[i], active, gamma)
                wave_b, _ = load(empty, active, gamma_b)
                true_target_waves.append(wave)
                wave_raw = cable(wave, true_drift[i])
                raw_target_waves.append(wave_raw)
                wave_b_raw = cable(wave_b, true_drift[i])
                data.append(wave_raw + timing['thermal_sigma']*raw_noise[i, :k])
                blank_data.append(wave_b_raw + timing['blank_sigma']*blank_noise[i])
                calibration_bias.append(rms(wave_b - load(empty, active, gamma_blank)[0]))
            floor = _development_noise(sf[0], calibrated_dev, active, gamma_nominal) if grid == 'fine' else 0.
            legal.update({f'{label}_raw': np.stack(data), f'{label}_blank': np.stack(blank_data),
                          f'{label}_gamma': gamma_nominal, f'{label}_gamma_blank': gamma_blank})
            sealed.update({f'{label}_wave_clean': np.stack(true_target_waves),
                           f'{label}_before_noise': np.stack(raw_target_waves),
                           f'{label}_blank_tolerance_rms': np.asarray(calibration_bias)})
            conditions[label] = dict(timing, type='internal', grid=grid, snr=snr, model_sigma=floor,
                                     n_active=na, k=k, ron=ron, loss=loss, tolerance=with_tolerance)

        label = f'{prefix}_static'
        timing = spec.time_budget(na, 1, spec.MAIN_SNR, 'static')
        gamma = np.zeros((1, nb))
        legal[f'{label}_raw'] = np.stack([cable(load(s, active, gamma)[0], d)
                                         for s, d in zip(sf[1:], true_drift)]) + timing['thermal_sigma']*raw_noise[:, :1]
        legal[f'{label}_blank'] = np.stack([cable(load(sf0, active, gamma)[0], d)
                                           for d in true_drift]) + timing['blank_sigma']*blank_noise
        legal[f'{label}_gamma'] = gamma
        legal[f'{label}_gamma_blank'] = np.repeat(gamma, spec.NB_BLANK, axis=0)
        conditions[label] = dict(timing, type='static', grid='fine', snr=spec.MAIN_SNR,
                                 model_sigma=_development_noise(sf[0], calibrated_dev, active, gamma),
                                 n_active=na, k=1)

        if na == 4:
            gamma_held = spec.loads(held, frequency=spec.H2_FREQUENCY)
            h2_obs = np.stack([load(s, active, gamma_held)[0] for s in z_to_s(zh2)[0]])
            h2_empty = load(z_to_s(zh20)[0], active, gamma_held)[0]
            sealed.update(h2_gamma=gamma_held, h2_code=held, h2_active=active, h2_clean=h2_obs,
                          h2_empty=h2_empty, h2_raw=h2_obs + spec.HOLDOUT_SIGMA*spec.noise(rng, h2_obs.shape))
    mismatches = {
        'train_with_blank_correction_each': [
            rms(ref - estimate) for ref, estimate in zip(sf[1:], z_to_s(zc[1:] + zf0 - zc0)[0])],
        'train_uncorrected_each': [rms(ref - estimate) for ref, estimate in zip(sf[1:], sc[1:])],
        'train_target_increment_rms': [rms(ref - sf0) for ref in sf[1:]],
        'h1_increment_rms': [rms(w - h1_empty) for w in h1_obs],
        'h2_increment_rms': [rms(w - sealed['h2_empty']) for w in sealed['h2_clean']],
    }
    metadata = dict(kind=kind, coarse=base.n, fine=fine.n, n_ports=n, frequency=spec.FREQUENCY,
                    h2_frequency=spec.H2_FREQUENCY, conditions=conditions, grid_diagnostics=mismatches,
                    audits=dict(coarse=ac, fine=af, h1=ah1, h2=ah2), seed=spec.SEED,
                    elapsed_s=perf_counter()-start)
    save_npz(output/f'legal_{kind}.npz', legal)
    save_npz(output/f'sealed_{kind}.npz', sealed)
    public_contract = {key: metadata[key] for key in ('kind', 'coarse', 'fine', 'n_ports', 'frequency', 'conditions')}
    (output/f'fit_contract_{kind}.json').write_text(json.dumps(public_contract, ensure_ascii=False, indent=2))
    (output/f'acquisition_{kind}.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(kind, 'wrote legal/sealed', len(conditions), 'conditions', round(perf_counter()-start, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['te', '3d', 'all'], default='all')
    parser.add_argument('--output', type=Path, default=HERE/'evidence')
    args = parser.parse_args()
    for kind in ('te', '3d') if args.kind == 'all' else (args.kind,):
        acquire(kind, args.output)


if __name__ == '__main__':
    main()
