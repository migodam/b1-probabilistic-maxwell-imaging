"""Keep exact historical training, and pack the two Fresnel campaigns by port."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.special import hankel1


TASK = Path(__file__).resolve().parents[1]
WORKSPACE = TASK.parents[2]
RAW_PATH = WORKSPACE / 'research' / 'delegated' / 'a2_literature' / 'data'
HISTORICAL_PATH = WORKSPACE / '.artifacts' / 'base_polarization_20261202' / 'run'
HISTORICAL_STEMS = ('shell', 'gaussian', 'sparse', 'ellipse', 'corner_gap')
MEASURED = (
    ('F01A','2001_iop_17_6_301','dielTM_dec8f',36,72,.72,.76,.16),
    ('F01B','2001_iop_17_6_301','twodielTM_8f',36,72,.72,.76,.16),
    ('F05A','2005_iop_21_6_S09','FoamDielInt',8,360,1.67,1.67,.15),
    ('F05B','2005_iop_21_6_S09','FoamDielExt',8,360,1.67,1.67,.15),
    ('F05C','2005_iop_21_6_S09','FoamTwinDiel',18,360,1.67,1.67,.15),
)
FREQ_GHZ = 4
C0 = 299792458.


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def save(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, **data)
    temporary.replace(path)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def directions(angles):
    return np.column_stack((np.cos(angles), np.sin(angles)))


def history(root, historical):
    table = []
    for j, shape in enumerate(HISTORICAL_STEMS):
        ident = f'H{j+1:02d}'
        observed, offline, originals = {}, {}, []
        for pol in ('tm','te'):
            original = f'bp2_20261202_{shape}_{pol.upper()}_pw18x36_train12x24_noise05'
            offline_data = load(historical / 'offline' / f'{original}.npz')
            train_data = load(historical / 'obs' / f'{original}.npz')
            source, receive = offline_data['tx_train'], offline_data['rx_train']
            if pol == 'tm':
                tx = directions(offline_data['theta'])
                xy = offline_data['rx_xy']
                k0 = train_data['k'].item()
                roi = np.array([-1.,1.,-1.,1.])
                eps_box = train_data['eps_box']
                train_geometry = dict(incident_directions=tx[source],receiver_points=xy[receive])
                held_tx = np.isin(np.arange(len(tx)), offline_data['tx_out'])
                held_rx = np.isin(np.arange(len(xy)), offline_data['rx_out'])
                offline = dict(incident_directions=tx,receiver_points=xy,k0=k0,roi=roi,
                               tx_hold=held_tx,rx_hold=held_rx,
                               double_hold=held_tx[:,None] & held_rx[None,:],
                               train_tx=source, train_rx=receive)
            else:
                assert np.array_equal(offline['train_tx'], source)
                assert np.array_equal(offline['train_rx'], receive)
                assert np.array_equal(offline['incident_directions'], directions(offline_data['theta']))
                assert np.array_equal(offline['receiver_points'], offline_data['rx_xy'])
            noise = offline_data['noise'].T
            clean = offline_data['clean'].T
            original_train = train_data['y'].T
            assert np.array_equal(clean[np.ix_(source,receive)] + noise, original_train)
            if pol == 'tm':
                offline['incidence_noise_direction'] = noise / np.linalg.norm(noise)
            else:
                assert np.allclose(offline['incidence_noise_direction'], noise / np.linalg.norm(noise), atol=1e-14)
            observed[f'train_{pol}'] = original_train
            observed[f'sigma_{pol}'] = np.linalg.norm(noise) / np.sqrt(2*noise.size)
            offline[f'truth_{pol}'] = clean
            offline[f'coarser_{pol}'] = offline_data['clean_check'].T
            offline[f'noise_{pol}'] = noise
            originals.append(original)
        save(root / 'online_input' / f'{ident}.npz', k0=k0, roi=roi, epsilon_bounds=eps_box,
             source_kind='plane', **train_geometry, **observed)
        save(root / 'sealed' / f'{ident}_all.npz', **offline)
        table.append(dict(id=ident, shape=shape, raw_ids=originals, train_ports=288, double_ports=72,
                          noise=.05, shared_normalized_noise=True))
    write(root / 'sealed' / 'historical.json', table)
    return table


def measured_rows(path, ns, nr):
    all_rows = np.loadtxt(path)
    rows = all_rows[all_rows[:,2] == FREQ_GHZ]
    tx, rx = rows[:,:2].astype(int).T - 1
    if not len(rows) or (tx.max(), rx.max()) != (ns-1, nr-1):
        raise ValueError(f'Unexpected Fresnel observation dimensions {path.name}')
    if len(np.unique(tx * nr + rx)) != len(rows):
        raise ValueError(f'Duplicate Fresnel target ports {path.name}')
    empty = np.full((ns,nr), np.nan+1j*np.nan)
    target = empty.copy()
    empty[tx,rx] = np.conj(rows[:,5] + 1j*rows[:,6])
    target[tx,rx] = np.conj(rows[:,3] + 1j*rows[:,4]) - empty[tx,rx]
    return target, empty


def unique(mask, orbit, excluded):
    candidates = np.flatnonzero(mask & ~np.isin(orbit, list(excluded)))
    values, first = np.unique(orbit.ravel()[candidates], return_index=True)
    chosen = np.zeros_like(mask)
    chosen.flat[candidates[first]] = True
    excluded.update(values.tolist())
    return chosen


def measured_split(observed, tx_degrees, rx_degrees, colocated):
    nt, nr = observed.shape
    st, rt = tx_degrees[:,None], rx_degrees[None,:]
    orbit = (np.minimum(st,rt) * 360 + np.maximum(st,rt) if colocated
             else np.arange(nt * nr).reshape(nt,nr))
    train_tx = np.arange(nt) % (2 if colocated else 3) != 1
    hold_tx = ~train_tx
    if colocated:
        hold_rx = (rx_degrees >= 239) & (rx_degrees < 306) & (rx_degrees % 3 == 0)
        hold_rx &= ~np.isin(rx_degrees, tx_degrees)
        train_rx = (rx_degrees % 5 == 1) & ~hold_rx & ~np.isin(rx_degrees, tx_degrees[hold_tx])
    else:
        hold_rx = np.arange(nr) % 3 == 1
        train_rx = ~hold_rx
    used = set()
    double = unique(observed & hold_tx[:,None] & hold_rx[None,:], orbit, used)
    source = unique(observed & hold_tx[:,None] & train_rx[None,:], orbit, used)
    receiver = unique(observed & train_tx[:,None] & hold_rx[None,:], orbit, used)
    fit = unique(observed & train_tx[:,None] & train_rx[None,:], orbit, used)
    splits = dict(double=double, source=source, receiver=receiver, train=fit)
    assert len(used) == sum(mask.sum() for mask in splits.values())
    assert all(mask.any() for mask in splits.values())
    assert not np.any(fit[hold_tx]) and not np.any(fit[:,hold_rx])
    if colocated:
        used_angle = np.union1d(tx_degrees[fit.any(axis=1)], rx_degrees[fit.any(axis=0)])
        held_angle = np.union1d(tx_degrees[double.any(axis=1)], rx_degrees[double.any(axis=0)])
        assert not np.intersect1d(used_angle,held_angle).size
    return splits, orbit


def calibrate(empty, source, receivers, k, pol):
    difference = receivers[None,:,:] - source[:,None,:]
    distance = np.linalg.norm(difference,axis=-1)
    colocation = distance <= 1e-14
    distance[colocation] = 1
    tx_radial = source / np.linalg.norm(source, axis=1, keepdims=True)
    rx_radial = receivers / np.linalg.norm(receivers, axis=1, keepdims=True)
    if pol == 'tm':
        kernel = .25j * hankel1(0, k*distance)
    else:
        direction = difference / distance[:,:,None]
        kernel = -.25 * hankel1(1,k*distance) * np.einsum('srj,rj->sr',direction,rx_radial)
    kernel[colocation] = 0
    separation = np.rad2deg(np.arccos(np.clip(-tx_radial @ rx_radial.T,-1,1)))
    gain = np.empty(len(source), complex)
    errors = []
    validation_deltas = []
    for j in range(len(source)):
        candidates = np.flatnonzero(np.isfinite(empty[j]) & (separation[j] <= 18.00000001))
        validate, fit = candidates[::3], np.delete(candidates,np.arange(0,len(candidates),3))
        if not len(fit) or not len(validate):
            raise ValueError('Empty-scene calibration has too few opposite antenna channels.')
        gain[j] = np.vdot(kernel[j,fit],empty[j,fit]) / np.vdot(kernel[j,fit],kernel[j,fit])
        pred = gain[j] * kernel[j]
        delta = pred[validate] - empty[j,validate]
        validation_deltas.extend(delta)
        errors.append(dict(source=j, fit=fit.tolist(), validation=validate.tolist(),
                           validation_relative=float(np.linalg.norm(delta) / np.linalg.norm(empty[j,validate]))))
    return gain, errors, float(np.linalg.norm(validation_deltas) / np.sqrt(2*len(validation_deltas)))


def lab(root, raw):
    catalog = []
    for ident, year, name, ns, nr, rsource, rreceive, side in MEASURED:
        tx_angle, rx_angle = np.arange(ns)*360//ns, np.arange(nr)*360//nr
        wavelength = C0 / (FREQ_GHZ * 1e9)
        source = rsource/wavelength * directions(np.deg2rad(tx_angle))
        receive = rreceive/wavelength * directions(np.deg2rad(rx_angle))
        roi = np.array([-side,side,-side,side]) / (2*wavelength)
        k0 = 2 * np.pi
        pols = ('tm','te') if year.startswith('2005') else ('tm',)
        filenames = {p:(name + (p.upper() if len(pols)==2 else '') + '.exp') for p in pols}
        pairs = {p:measured_rows(raw/year/filename,ns,nr) for p,filename in filenames.items()}
        available = np.logical_and.reduce([np.isfinite(y) for y, _ in pairs.values()])
        masks, orbit = measured_split(available,tx_angle,rx_angle,rsource==rreceive)
        fit_tx, fit_rx = masks['train'].any(axis=1), masks['train'].any(axis=0)
        fit = np.ix_(fit_tx,fit_rx)
        common = dict(k0=k0,roi=roi, source_kind='point',epsilon_bounds=[1.,8.],
                      wavelength_m=wavelength)
        observed = dict(source_positions=source[fit_tx],receiver_points=receive[fit_rx])
        frozen = dict(source_positions=source,receiver_points=receive, orbit=orbit,
                      observed=available, tx_degrees=tx_angle, rx_degrees=rx_angle,
                      **{f'{key}_hold' if key!='train' else 'train_mask':v for key,v in masks.items()})
        calibration = {}
        for pol,(target,empty) in pairs.items():
            gain, cal, scale = calibrate(empty,source,receive,k0,pol)
            sigma = max(scale,.05*np.linalg.norm(target[masks['train']])/np.sqrt(2*masks['train'].sum()))
            observed.update({f'train_{pol}':np.where(masks['train'][fit],target[fit],0),
                             f'mask_{pol}':masks['train'][fit], f'sigma_{pol}':sigma,
                             f'source_gains_{pol}':gain[fit_tx]})
            frozen.update({f'truth_{pol}':np.where(available,target,0),
                           f'source_gains_{pol}':gain})
            calibration[pol] = dict(sourcewise=cal, sigma_real_component=sigma,
                                    empty_validation_absolute_scale=scale,
                                    median_empty_validation_relative=float(np.median(
                                        [row['validation_relative'] for row in cal])))
        save(root/'online_input'/f'{ident}.npz', **common, **observed)
        save(root/'sealed'/f'{ident}_all.npz', **common, **frozen)
        catalog.append(dict(id=ident,target=name,year=year[:4],freq_GHz=FREQ_GHZ,
                            raw_paths=[str(Path(year)/path) for path in filenames.values()],
                            source_radius_m=rsource, receiver_radius_m=rreceive,
                            pols=pols, roi_m=side, counts={k:int(v.sum()) for k,v in masks.items()},
                            calibration=calibration))
    write(root/'sealed'/'fresnel.json',catalog)
    return catalog


def main():
    cli = ArgumentParser()
    cli.add_argument('--out', type=Path, default=TASK/'run')
    cli.add_argument('--raw', type=Path, default=RAW_PATH)
    cli.add_argument('--historical', type=Path, default=HISTORICAL_PATH)
    args = cli.parse_args()
    historical = history(args.out, args.historical)
    measured = lab(args.out,args.raw)
    for row in measured:
        print(row['id'], row['counts'], {p:x['median_empty_validation_relative']
                                          for p,x in row['calibration'].items()})
    print(f'{len(historical)} historical objects and {len(measured)} measured configurations')


if __name__ == '__main__':
    main()
