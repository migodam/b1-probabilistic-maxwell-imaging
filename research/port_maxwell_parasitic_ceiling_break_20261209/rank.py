"""Separate algebraic material rank, noise-weighted rank, and network rank."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import qr, svdvals
from threadpoolctl import threadpool_limits

from acquire import HERE, rms, save_npz
import design as spec
from forward import build
from network import exterior, load, passive_indices, real_rows, upper, upper_jac, z_to_s


def _source_jac(wave):
    na = wave.shape[-1]
    pattern = np.eye(na)
    jac = wave[..., None] * (pattern[:, None, :] + pattern[None, :, :])
    return upper_jac(np.concatenate((jac, 1j*jac), axis=-1))


def _reciprocal_basis(n):
    a, b = np.triu_indices(n)
    j = np.zeros((n, n, len(a)), complex)
    j[a, b, np.arange(len(a))] = j[b, a, np.arange(len(a))] = 1.
    return np.concatenate((j, 1j*j), axis=-1)


def _combined(target, blank, sigma, blank_sigma):
    return np.vstack((real_rows(target/sigma), real_rows(blank/blank_sigma)))


def _projected(scattering, active, gamma, j, codes, blank_codes, sigma, blank_sigma):
    blank_gamma = spec.loads(blank_codes)
    wt = load(scattering, active, gamma)[0]
    wb = load(scattering, active, blank_gamma)[0]
    mat = _combined(j, np.zeros((*upper(wb).shape, j.shape[-1])), sigma, blank_sigma)
    drift = _combined(_source_jac(wt), _source_jac(wb), sigma, blank_sigma)
    # A uniform component error of ±0.5% is fixed across the entire session.
    # Draws are independent over parasitic element, state and component.
    shape = (gamma.shape[1], 3, 3)
    u = []
    for index in np.ndindex(shape):
        tol = np.ones(shape)
        tol[index] += .005
        target_plus = load(scattering, active, spec.loads(codes, tolerance=tol))[0]
        blank_plus = load(scattering, active, spec.loads(blank_codes, tolerance=tol))[0]
        tol[index] -= .01
        target_minus = load(scattering, active, spec.loads(codes, tolerance=tol))[0]
        blank_minus = load(scattering, active, spec.loads(blank_codes, tolerance=tol))[0]
        dt = upper(target_plus - target_minus)[..., None] / (2*np.sqrt(3))
        db = upper(blank_plus - blank_minus)[..., None] / (2*np.sqrt(3))
        u.append(_combined(dt, db, sigma, blank_sigma)[:, 0])
    u = np.stack(u, axis=1)
    left, s, _ = np.linalg.svd(u, full_matrices=False)
    adjustment = 1/np.sqrt(1+s**2)-1
    mat += left @ (adjustment[:, None] * (left.T @ mat))
    drift += left @ (adjustment[:, None] * (left.T @ drift))
    q, _ = qr(drift, mode='economic')
    return mat - q @ (q.T @ mat)


def _db(x):
    return float(20*np.log10(max(float(x), 1e-30)))


def _ranks(s, scale, thermal, contract=None):
    numerical = int(np.count_nonzero(s > s[0]*1e-10)) if len(s) else 0
    detection = int(np.count_nonzero(s*scale/thermal >= 1))
    noise_gate = int(np.count_nonzero(contract*scale >= 1)) if contract is not None else detection
    return numerical, detection, noise_gate


def analyze(kind, evidence):
    work = np.load(evidence/f'legal_{kind}.npz', allow_pickle=False)
    model = build(kind)
    base_jacobians = {}
    rows = []
    paths = []
    scales = .10*np.sqrt(np.prod(model.shape))
    rng = np.random.default_rng(spec.SEED + 55 + int(kind == '3d'))
    for obj, x in (('empty', np.zeros(model.shape)), ('dev', spec.material(model, -1))):
        z, jz = model.forward(x, jac=True)
        full_s, full_j = z_to_s(z, jz)
        base_jacobians.update({f'{obj}_Z': z, f'{obj}_J_Z': jz, f'{obj}_S': full_s, f'{obj}_J_S': full_j})
        for n in ((12, 16) if kind == 'te' else (12,)):
            scatter = full_s[:n, :n]
            jac = full_j[:n, :n]
            full_rank_j = real_rows(upper_jac(jac))
            fs = svdvals(full_rank_j)
            for db in (65, 85):
                thermal = spec.time_budget(n, 1, db, mode='full')['thermal_sigma']
                numerical, detection, effective = _ranks(fs, scales, thermal)
                rows.append(dict(fixture=kind, array=n, anchor=obj, active=n, method='full', k=1, snr=db,
                                 numeric=numerical, thermal_effective=detection, tolerance_effective=effective,
                                 network_numeric=n*(n+1), count_ceiling=min(full_rank_j.shape[-1], n*(n+1)),
                                 spectrum_max=fs[0], threshold_raw=thermal/scales))
            base_jacobians[f'{obj}_{n}_full_singular'] = fs
            for na in (2, 4):
                p = f'p{na}'
                active = np.asarray(spec.ACTIVE[kind][na])
                if kind == 'te' and n == 12 and na == 4:
                    active = np.array([2, 6, 9, 11])
                if n == model.ports:
                    code = work[f'{p}_code']
                    binary = work[f'{p}_code_binary']
                    blank = work[f'{p}_code_blank']
                else:
                    code = spec._distinct_codes(rng, n-na, 60)
                    binary = spec._distinct_codes(rng, n-na, 60, states=(0, 2))
                    blank = spec._distinct_codes(rng, n-na, spec.NB_BLANK, exclude=code)
                topology = {
                    'external': rng.uniform(.015, .12, (60, na)) + 1j*rng.uniform(-.55, .55, (60, na)),
                    'internal_binary': binary,
                    'internal_ternary': code,
                }
                for mode, setting in topology.items():
                    key = f'{obj}_{n}_{p}_{mode}'
                    if mode == 'external':
                        w, j = exterior(scatter, active, setting, jac)
                        _, jnet = exterior(scatter, active, setting, _reciprocal_basis(n))
                    else:
                        gamma = spec.loads(setting)
                        w, j = load(scatter, active, gamma, jac)
                        _, jnet = load(scatter, active, gamma, _reciprocal_basis(n))
                    j = upper_jac(j)
                    jnet = upper_jac(jnet)
                    base_jacobians.update({f'{key}_J': j, f'{key}_patterns': setting,
                                           f'{key}_W': w, f'{key}_active': active})
                    for k in spec.K_VALUES:
                        a = real_rows(j[:k])
                        s = svdvals(a)
                        net_s = svdvals(real_rows(jnet[:k]))
                        base_jacobians.update({f'{key}_k{k}_singular': s, f'{key}_k{k}_network_singular': net_s})
                        for db in (65, 85):
                            timing = spec.time_budget(na, k, db,
                                                      mode='switched_external' if mode == 'external' else 'internal')
                            thermal = timing['thermal_sigma']
                            adjusted = None
                            if mode == 'internal_ternary':
                                if obj == 'empty' and k in (30, 60):
                                    adjusted = svdvals(_projected(scatter, active, gamma[:k], j[:k],
                                                                  setting[:k], blank, thermal, timing['blank_sigma']))
                                    base_jacobians[f'{key}_k{k}_s{db}_marginal_singular'] = adjusted
                            numeric, det, eff = _ranks(s, scales, thermal, adjusted)
                            count = na*(na+1)
                            upper_bound = count if mode == 'external' else min(n*(n+1), k*count)
                            if mode == 'internal_binary':
                                upper_bound = min(upper_bound, n*(n+1) - 2*(n-na))
                            rows.append(dict(fixture=kind, array=n, anchor=obj, active=na, method=mode,
                                             k=k, snr=db, numeric=numeric, thermal_effective=det,
                                             tolerance_effective=eff if adjusted is not None else '',
                                             network_numeric=int(np.count_nonzero(net_s > net_s[0]*1e-10)),
                                             count_ceiling=min(j.shape[-1], upper_bound), spectrum_max=s[0],
                                             threshold_raw=thermal/scales))
                if obj == 'empty':
                    passive = passive_indices(n, active)
                    sab = scatter[np.ix_(active, passive)]
                    sba = scatter[np.ix_(passive, active)]
                    saa = scatter[np.ix_(active, active)]
                    for ron in (2, 3.5, 5):
                        for loss in (0, 3, 6):
                            gamma = spec.loads(code[:30], ron=ron, loss=loss)
                            first = (sab[None]*gamma[:, None]) @ sba
                            recurrent = load(scatter, active, gamma)[0] - saa
                            z_ref = full_s[:n, :n].copy()
                            z_ref[np.ix_(active, passive)] = 0
                            z_ref[np.ix_(passive, active)] = 0
                            null = load(z_ref, active, gamma)[0] - saa
                            paths.append(dict(fixture=kind, array=n, active=na, ron=ron, extra_loss_db=loss,
                                              one_way_ab_median_db=_db(np.median(np.abs(sab))),
                                              median_single_round_trip_db=_db(np.median(np.abs(sab))**2),
                                              first_return_db=_db(rms(first)),
                                              recurrent_return_db=_db(rms(recurrent)),
                                              differential_code_return_db=_db(rms(recurrent-recurrent.mean(0))),
                                              disconnected_return_rms=rms(null),
                                              rms_reflection=rms(gamma)))
    work.close()
    save_npz(evidence/f'rank_arrays_{kind}.npz', base_jacobians)
    return rows, paths


def _write_table(rows, filename):
    with filename.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(evidence, figures):
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.6), layout='constrained', sharey=True)
    arrays = {k: np.load(evidence/f'rank_arrays_{k}.npz') for k in ('te', '3d')}
    colors = {'external': '#55565f', 'internal_binary': '#ce783a',
              'internal_ternary': '#116a78', 'full': '#735399'}
    for col, (kind, n) in enumerate((('te', 12), ('te', 16), ('3d', 12))):
        data = arrays[kind]
        for row, na in enumerate((2, 4)):
            ax = axes[row, col]
            for label, color in colors.items():
                key = f'empty_{n}_full_singular' if label == 'full' else f'empty_{n}_p{na}_{label}_k60_singular'
                s = data[key]
                if label == 'full':
                    sigma = spec.time_budget(n, 1, 65, mode='full')['thermal_sigma']
                else:
                    sigma = spec.time_budget(na, 60, 65)['thermal_sigma']
                scale = .1*np.sqrt(data['empty_J_S'].shape[-1])
                ax.semilogy(np.arange(len(s))+1, np.maximum(s*scale/sigma, 1e-12),
                            color=color, label=label.replace('_', ' '), lw=1.9)
            marginal = data[f'empty_{n}_p{na}_internal_ternary_k60_s65_marginal_singular']
            ax.semilogy(np.arange(len(marginal))+1, np.maximum(marginal*scale, 1e-12), color=colors['internal_ternary'],
                        linestyle=':', lw=1.35, label='3-state, cables + load uncertainty')
            ax.axvline(na*(na+1), linestyle='--', color='#545760', linewidth=1)
            ax.axhline(1, linestyle=':', color='#545760', linewidth=1)
            ax.set_ylim(1e-9, 1e5)
            ax.set_xlim(1, n*(n+1)+5)
            ax.grid(alpha=.16, axis='y')
            ax.set_title(f'{"2D TE" if kind == "te" else "3D open PEC"} · {n} modes · {na} active')
            if col == 0:
                ax.set_ylabel('Signal / real-channel thermal noise')
            if row == 1:
                ax.set_xlabel('Real material singular direction')
    for arr in arrays.values():
        arr.close()
    axes[1, 2].legend(loc='upper right', fontsize=8)
    fig.suptitle('Switchable internal terminations lift the material rank ceiling', fontsize=17)
    fig.savefig(figures/'material_rank_spectra.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'evidence')
    parser.add_argument('--figures', type=Path, default=HERE/'figures')
    args = parser.parse_args()
    rows, hardware = [], []
    with threadpool_limits(limits=1):
        for kind in ('te', '3d'):
            r, h = analyze(kind, args.evidence)
            rows.extend(r)
            hardware.extend(h)
    _write_table(rows, args.evidence/'rank.csv')
    _write_table(hardware, args.evidence/'radiative_paths.csv')
    args.figures.mkdir(parents=True, exist_ok=True)
    make_plots(args.evidence, args.figures)


if __name__ == '__main__':
    main()
