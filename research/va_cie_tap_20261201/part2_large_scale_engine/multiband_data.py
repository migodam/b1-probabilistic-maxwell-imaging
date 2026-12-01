"""Frozen Part 2 scalar-TM observations and an independent scoring loader.

The online loader opens only online/<case_id>.npz. Generate or audit where
the independent offline files from Track A and Part 2 are available.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from math import ceil, pi, sqrt
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

HERE = Path(__file__).resolve().parent
TRACK_A_DEFAULT = HERE.parents[1] / 'hc_cie_large_scale_20261130' / 'track_A'
if (HERE / 'inherited' / 'track_a').is_dir():
    TRACK_A_DEFAULT = HERE / 'inherited' / 'track_a'
TRACK_A = Path(os.environ.get('PART2_TRACK_A_ROOT', str(TRACK_A_DEFAULT))).resolve()
if not (TRACK_A / 'large_data.py').is_file():
    raise ImportError(f'Set PART2_TRACK_A_ROOT to the Track A source directory, currently {TRACK_A}')
sys.path.insert(0, str(TRACK_A))
import large_data as track

DEFAULT_ROOT = HERE / 'dataset_multiband'
FINE_SIDE = 256
LAYOUTS = {1: (12, 16), 2: (16, 24), 3: (24, 32),
           4: (32, 48), 6: (48, 64), 8: (64, 72)}
SCHEDULES = {
    6: {'dense': (1, 2, 4, 6), 'sparse': (1, 3, 6)},
    8: {'dense': (1, 2, 4, 6, 8), 'sparse': (1, 3, 8)},
}
VIEWS = {6: (96, 128), 8: (128,)}
REUSED = {6: (0, 1, 3, 6), 8: (5, 8, 10)}
NEW = {6: tuple(range(12, 20)), 8: (*range(20, 28), 31)}
DEVELOPMENT = {6: 0, 8: 1}
REUSED_BANDS = {2: (6, 0), 6: (6, 1), 8: (8, 1)}
NOISE_LEVELS = (.06, .075, .09)
NOISE_ENTROPY = 2026120102
RTOL = track.RTOL_FINE


@dataclass(frozen=True)
class Case:
    id: str
    index: int
    scale: int
    cohort: str
    peak: float | None

    @property
    def frequencies(self):
        return tuple(sorted(set(SCHEDULES[self.scale]['dense'] + SCHEDULES[self.scale]['sparse'])))


@dataclass(frozen=True)
class MultiBandScan:
    id: str
    side: int
    scale: int
    centers: np.ndarray
    radius: float
    roi_mask: np.ndarray
    bands: tuple[track.BandInput, ...]
    band_sides: tuple[int, ...]
    metadata: dict

    @property
    def high(self):
        return self.bands[-1]

    @property
    def low(self):
        return self.bands[0] if len(self.bands) > 1 else None


@dataclass(frozen=True)
class MultiBandTruth:
    id: str
    side: int
    material: np.ndarray
    support_fraction: np.ndarray
    bands: tuple[track.OfflineBand, ...]
    provenance: dict

    @property
    def high(self):
        return self.bands[-1]


def cases(cohort='all'):
    """Return public IDs. The generation manifest records private material assignments."""
    development = [Case(f'part2_dev_{scale}l', i, scale, 'development', None)
                   for scale, i in DEVELOPMENT.items()]
    reused = [Case(f'part2_main_{i:04d}__{scale}l', i, scale, 'track_a_exposed', None)
              for scale, indices in REUSED.items() for i in indices]
    fresh = [Case(f'part2_main_{i:04d}__{scale}l', i, scale, 'fresh',
                  3.15 + 2.70 * ((j * 5) % 17) / 16)
             for j, (scale, i) in enumerate((scale, i) for scale, indices in NEW.items() for i in indices)]
    if cohort == 'development':
        return development
    if cohort == 'fresh':
        return fresh
    if cohort == 'exposed':
        return reused
    if cohort == 'main':
        return fresh + reused
    if cohort == 'all':
        return development + reused + fresh
    raise ValueError(f'Unknown cohort {cohort}')


def _indices(frequency):
    tx_count, rx_count = LAYOUTS[frequency]
    return track._uniform_ids(tx_count), track._uniform_ids(rx_count, phase=3)


def _plan(case, frequency):
    tx, rx = _indices(frequency)
    two_ka = 2 * 2 * pi * frequency / track.DOMAIN_SIZE * track.ROI_RADIUS
    if min(len(tx), len(rx)) < ceil(two_ka):
        raise ValueError('Angular acquisition is below the frozen 2ka condition')
    all_tx, all_rx = (np.unique(np.concatenate(x)) for x in
                      zip(*[_indices(f) for f in case.frequencies], strict=True))
    retained = track._holdout(all_tx, all_rx)
    return dict(electrical=frequency, two_ka=two_ka, master_tx=tx, master_rx=rx,
                holdout=retained, holdout_rx=rx)


def _source(case, frequency):
    if case.cohort == 'track_a_exposed':
        entry = REUSED_BANDS.get(frequency)
        if entry is not None:
            scale, number = entry
            return 'dataset_main_m4', track.case_name(case.index, scale), number
    if case.cohort == 'development':
        if case.scale == 6 and frequency == 2:
            return 'dataset_development', track.case_name(case.index, 6, cohort='development'), 0
        if frequency == case.scale:
            return ('dataset_development',
                    track.case_name(case.index, case.scale, cohort='development'), 1)
    return None


def _stamp(frequency):
    return f'f{frequency:g}_'


def _read_reused(case, frequency, plan, material):
    source = _source(case, frequency)
    if source is None:
        return None
    dataset, case_id, number = source
    base = TRACK_A / dataset
    stamp = f'b{number}_'
    with np.load(base / 'offline' / f'{case_id}.npz', allow_pickle=False) as archive:
        if not np.array_equal(material, archive['material_fine']):
            raise ValueError(f'Track A fine material differs for {case_id}')
        tx = archive[stamp + 'master_tx_index']
        rx = archive[stamp + 'master_rx_index']
        requested_tx, requested_rx = plan['master_tx'], plan['master_rx']
        if not np.isin(requested_tx, tx).all() or not np.isin(requested_rx, rx).all():
            raise ValueError(f'Track A geometry differs for {case_id}, {frequency} wavelength')
        train = np.ix_(np.searchsorted(rx, requested_rx), np.searchsorted(tx, requested_tx))
        holdout = archive[stamp + 'heldout_index']
        source_index = archive[stamp + 'source_index']
        residual = archive[stamp + 'source_relative_residual']
        positions = {int(i): j for j, i in enumerate(source_index)}
        used_positions = [positions[int(i)] for i in np.r_[requested_tx, holdout]]
        rows = np.searchsorted(rx, requested_rx)
        arrays = dict(
            clean=archive[stamp + 'clean'][train],
            noisy=archive[stamp + 'noisy'][train],
            heldout_master_clean=archive[stamp + 'holdout_master_clean'][rows],
            heldout_master_noisy=archive[stamp + 'holdout_master_noisy'][rows],
            source_index=source_index[used_positions],
            source_relative_residual=residual[used_positions],
        )
    with np.load(base / 'online' / f'{case_id}.npz', allow_pickle=False) as archive:
        public = json.loads(archive['metadata'].item())
        if (public['fine_side'] != FINE_SIDE
                or public['bands'][number]['electrical'] != frequency
                or not np.array_equal(archive[stamp + 'Y'][train], arrays['noisy'])
                or not archive[stamp + 'mask'][train].all()):
            raise ValueError(f'Track A online acquisition differs for {case_id}')
        arrays['noise_sigma'] = np.asarray(public['bands'][number]['noise_sigma'])
    receipt_path = base / 'forward' / f'{case_id}.json'
    original = json.loads(receipt_path.read_text())
    original_band = original['bands'][number]
    if not original['qualified'] or not original_band['qualified']:
        raise ValueError(f'Track A forward failed original qualification for {case_id}')
    plan['holdout'] = holdout
    receipt = dict(origin='track_a_frozen_exact_subset', original_acquisition=original_band,
                   source_data=f'{dataset}/online/{case_id}.npz',
                   source_offline=f'{dataset}/offline/{case_id}.npz',
                   source_receipt=str(receipt_path.relative_to(TRACK_A)), generation_wall_seconds=0.,
                   generation_cpu_seconds=0.)
    return arrays, receipt


def _check_band(case, plan, arrays):
    tx, rx, holdout = (plan[name] for name in ('master_tx', 'master_rx', 'holdout'))
    all_tx, all_rx = (np.unique(np.concatenate(x)) for x in
                      zip(*[_indices(f) for f in case.frequencies], strict=True))
    forbidden = np.r_[all_tx, all_rx, (all_rx + track.ANGLE_MASTER // 2) % track.ANGLE_MASTER]
    source_index = arrays['source_index']
    residual = arrays['source_relative_residual']
    rel_noise = np.linalg.norm(arrays['noisy'] - arrays['clean']) / np.linalg.norm(arrays['clean'])
    if not (.05 <= rel_noise <= .10
            and len(holdout) == len(np.unique(holdout)) == 16
            and not np.isin(holdout, forbidden).any()
            and np.array_equal(source_index, np.r_[tx, holdout])
            and residual.shape == source_index.shape and np.isfinite(residual).all()
            and (residual >= 0).all() and (residual <= RTOL).all()
            and arrays['clean'].shape == arrays['noisy'].shape == (len(rx), len(tx))
            and arrays['heldout_master_clean'].shape == arrays['heldout_master_noisy'].shape
            == (len(rx), 16)
            and all(np.isfinite(arrays[name]).all() for name in
                    ('clean', 'noisy', 'heldout_master_clean', 'heldout_master_noisy', 'noise_sigma'))):
        raise ValueError(f'{case.id}, {plan["electrical"]}λ violates the frozen data contract')
    return float(rel_noise)


def _fresh_band(case, plan, material, *, device, backend, maxiter, rhs_chunk):
    begin, cpu_begin = perf_counter(), process_time()
    arrays, original = track._fine_band(
        material, FINE_SIDE, plan, device=device, method='helmholtz9',
        backend=backend, maxiter=maxiter, restart=48, rhs_chunk=rhs_chunk, reduce_to_support=True,
    )
    if arrays is None:
        return None, original
    frequency = plan['electrical']
    stream = 1 if case.cohort == 'development' else 2
    noise_seed = [NOISE_ENTROPY, stream, case.index, case.scale, frequency]
    rng = np.random.default_rng(np.random.SeedSequence(noise_seed))
    clean, retained = arrays['clean'], arrays['heldout_master_clean']
    level = NOISE_LEVELS[(case.index + case.scale) % len(NOISE_LEVELS)]
    sigma = level * np.linalg.norm(clean) / sqrt(clean.size)
    arrays.update(noisy=clean + sigma * track._unit_complex_noise(rng, clean.shape),
                  heldout_master_noisy=retained + sigma * track._unit_complex_noise(rng, retained.shape),
                  noise_sigma=np.asarray(sigma))
    return arrays, dict(origin='part2_new_fine_forward', original_acquisition=original,
                        noise_seed=noise_seed, nominal_relative_noise=level,
                        generation_wall_seconds=perf_counter() - begin,
                        generation_cpu_seconds=process_time() - cpu_begin)


def _acquire_band(root, case, frequency, material, **options):
    checkpoint = root / '.acquisition' / case.id / f'{frequency}.npz'
    plan = _plan(case, frequency)
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as archive:
            receipt = json.loads(archive['receipt'].item())
            plan['holdout'] = archive['heldout_index']
            arrays = {name: archive[name] for name in archive.files
                      if name not in ('receipt', 'heldout_index')}
        _check_band(case, plan, arrays)
        return plan, arrays, receipt
    frozen = _read_reused(case, frequency, plan, material)
    arrays, receipt = frozen if frozen is not None else _fresh_band(case, plan, material, **options)
    if arrays is None:
        path = root / 'failed_forward' / f'{case.id}__{frequency}l.json'
        track._atomic_json(path, receipt)
        raise RuntimeError(f'Fine forward did not qualify for {case.id}, {frequency}λ: {path}')
    receipt.update(electrical=frequency, two_ka=plan['two_ka'], n_tx=len(plan['master_tx']),
                   n_rx=len(plan['master_rx']), holdout_n_tx=len(plan['holdout']),
                   actual_relative_noise=_check_band(case, plan, arrays),
                   max_original_source_relative_residual=float(arrays['source_relative_residual'].max()))
    track._atomic_npz(checkpoint, **arrays, heldout_index=plan['holdout'],
                      receipt=np.asarray(json.dumps(receipt)))
    print(f'BAND {case.id} {frequency}λ {receipt["origin"]} '
          f'{receipt["generation_wall_seconds"]:.2f}s '
          f'r={receipt["max_original_source_relative_residual"]:.3g}', flush=True)
    return plan, arrays, receipt


def _paths(root, case_id):
    if Path(case_id).name != case_id:
        raise ValueError('Invalid observation ID')
    return (root / 'online' / f'{case_id}.npz', root / 'offline' / f'{case_id}.npz',
            root / 'forward' / f'{case_id}.json')


def _case_material(case):
    source = _source(case, case.scale)
    if source is None:
        return track.make_material(case.index, FINE_SIDE, peak=case.peak)
    dataset, case_id, _ = source
    path = TRACK_A / dataset / 'offline' / f'{case_id}.npz'
    with np.load(path, allow_pickle=False) as archive:
        return (archive['material_fine'], archive['support_fraction_fine'],
                json.loads(archive['metadata'].item()))


def generate(root, case, *, device='cpu', backend='scipy', maxiter=320, rhs_chunk=4):
    root = Path(root)
    online_path, offline_path, receipt_path = _paths(root, case.id)
    if all(x.is_file() for x in (online_path, offline_path, receipt_path)):
        return json.loads(receipt_path.read_text())
    start, cpu_start = perf_counter(), process_time()
    material, support, provenance = _case_material(case)
    if not 3. <= material.max() <= 6.:
        raise ValueError(f'Material outside 3–6 contrast range for {case.id}')
    provenance.update(part2_case=asdict(case), exposure=case.cohort)
    online, offline, receipts, bands = {}, {}, [], []
    # Terminal first after 1λ allows quick assessment of both hard acquisition bands.
    band_order = (1, case.scale, *[f for f in case.frequencies if f not in (1, case.scale)])
    acquired = {f: _acquire_band(root, case, f, material, device=device, backend=backend,
                                 maxiter=maxiter, rhs_chunk=rhs_chunk) for f in band_order}
    for frequency in case.frequencies:
        plan, arrays, receipt = acquired[frequency]
        receipts.append(receipt)
        tx, rx, holdout = (plan[name] for name in ('master_tx', 'master_rx', 'holdout'))
        public_band = dict(electrical=frequency, two_ka=plan['two_ka'], n_tx=len(tx), n_rx=len(rx),
                           noise_sigma=float(arrays['noise_sigma']))
        bands.append(public_band)
        stamp = _stamp(frequency)
        online.update({stamp + name: value for name, value in
                       dict(Y=arrays['noisy'], mask=np.ones(arrays['noisy'].shape, dtype=bool),
                            tx_index=tx, rx_index=rx).items()})
        kept = {name: value for name, value in arrays.items() if name != 'noise_sigma'}
        offline.update({stamp + name: value for name, value in
                        dict(kept, tx_index=tx, rx_index=rx, heldout_index=holdout).items()})
    public = dict(id=case.id, scale=case.scale, coarse_sides=VIEWS[case.scale],
                  fine_side=FINE_SIDE, bands=bands, schedules=SCHEDULES[case.scale],
                  angular_master_count=track.ANGLE_MASTER, domain_size=track.DOMAIN_SIZE,
                  receiver_radius=track.RECEIVER_RADIUS, roi_radius=track.ROI_RADIUS,
                  polarization='2D scalar TM',
                  array='full circle plane-wave Tx and finite-ring scattered-field Rx')
    for side in VIEWS[case.scale]:
        offline[f'material_{side}'] = track.pixel_average(material, FINE_SIDE, side)
        offline[f'support_fraction_{side}'] = track.pixel_average(support, FINE_SIDE, side)
    track._atomic_npz(offline_path, **offline, material_fine=material, support_fraction_fine=support,
                      public=np.asarray(json.dumps(public)), provenance=np.asarray(json.dumps(provenance)))
    track._atomic_npz(online_path, **online, metadata=np.asarray(json.dumps(public)))
    receipt = dict(id=case.id, scale=case.scale, cohort=case.cohort, qualified=True,
                   coarse_sides=VIEWS[case.scale], bands=receipts,
                   elapsed_wall_seconds=perf_counter() - start,
                   elapsed_cpu_seconds=process_time() - cpu_start)
    track._atomic_json(receipt_path, receipt)
    for checkpoint in (root / '.acquisition' / case.id).glob('*.npz'):
        checkpoint.unlink()
    print(f'SEALED {case.id} {receipt["elapsed_wall_seconds"]:.2f}s', flush=True)
    return receipt


def _grid(side):
    centers = track.coords(side)
    return centers, track.DOMAIN_SIZE / (side * sqrt(pi)), (centers**2).sum(axis=1) <= track.ROI_RADIUS**2


def load_online(root, case_id, side, *, frequencies=None, points_per_wavelength=None):
    """Read exactly the requested observed bands, constructing their public port matrices."""
    online_path, _, _ = _paths(Path(root), case_id)
    with np.load(online_path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].item())
        if side not in metadata['coarse_sides']:
            raise ValueError(f'{side} is not a declared reconstruction side for {case_id}')
        by_frequency = {band['electrical']: band for band in metadata['bands']}
        requested = tuple(by_frequency if frequencies is None else frequencies)
        if not requested or len(set(requested)) != len(requested) or any(f not in by_frequency for f in requested):
            raise ValueError(f'Invalid requested frequencies {requested} for {case_id}')
        bands, band_sides = [], []
        centers, radius, roi_mask = _grid(side)
        for frequency in requested:
            stamp = _stamp(frequency)
            tx, rx = archive[stamp + 'tx_index'], archive[stamp + 'rx_index']
            tx_angles, rx_angles = track.angles(tx), track.angles(rx)
            if points_per_wavelength is None:
                band_side = side
            else:
                band_side = min(side, ceil(points_per_wavelength * frequency))
                if band_side < 2:
                    raise ValueError('Every band grid must contain at least two cells per side')
            grid = centers if band_side == side else track.coords(band_side)
            bands.append(track.BandInput(
                frequency, 2 * pi * frequency / track.DOMAIN_SIZE,
                track.source_matrix(grid, frequency, tx_angles),
                track.receiver_matrix(grid, band_side, frequency, rx_angles),
                archive[stamp + 'Y'], archive[stamp + 'mask'], tx, rx, tx_angles, rx_angles,
                track.receiver_coordinates(rx_angles), by_frequency[frequency]['noise_sigma'],
            ))
            band_sides.append(band_side)
    return MultiBandScan(case_id, side, metadata['scale'], centers, radius, roi_mask,
                         tuple(bands), tuple(band_sides), metadata)


def load_band(root, case_id, side, frequency):
    return load_online(root, case_id, side, frequencies=(frequency,)).bands[0]


def load_offline(root, case_id, side):
    """Offline scoring only, after freezing the associated predictions."""
    _, offline_path, _ = _paths(Path(root), case_id)
    with np.load(offline_path, allow_pickle=False) as archive:
        provenance = json.loads(archive['provenance'].item())
        metadata = json.loads(archive['public'].item())
        label = 'fine' if side == metadata['fine_side'] else str(side)
        if label != 'fine' and side not in metadata['coarse_sides']:
            raise ValueError(f'{side} is not a declared scoring side for {case_id}')
        bands = []
        for band in metadata['bands']:
            frequency = band['electrical']
            stamp = _stamp(frequency)
            def read(name):
                return archive[stamp + name]
            tx, rx, holdout = read('tx_index'), read('rx_index'), read('heldout_index')
            rx_angles = track.angles(rx)
            clean, noisy = read('heldout_master_clean'), read('heldout_master_noisy')
            bands.append(track.OfflineBand(
                frequency, read('clean'), read('noisy'), tx, rx, clean, noisy,
                track.angles(holdout), holdout, rx, rx_angles, track.receiver_coordinates(rx_angles),
                read('source_relative_residual'), read('source_index'), clean, noisy,
            ))
        return MultiBandTruth(case_id, side, archive[f'material_{label}'],
                              archive[f'support_fraction_{label}'], tuple(bands), provenance)


def audit_dataset(root, selected):
    """Check sealed acquisitions without running or reading any inverse predictions."""
    entries, missing = [], []
    for case in selected:
        public_path, private_path, receipt_path = _paths(Path(root), case.id)
        if not all(path.is_file() for path in (public_path, private_path, receipt_path)):
            missing.append(case.id)
            continue
        receipt = json.loads(receipt_path.read_text())
        with (np.load(public_path, allow_pickle=False) as public,
              np.load(private_path, allow_pickle=False) as private):
            metadata = json.loads(public['metadata'].item())
            provenance = json.loads(private['provenance'].item())
            bands = {item['electrical']: item for item in metadata['bands']}
            public_keys = {'metadata'}
            for f in case.frequencies:
                public_keys.update(_stamp(f) + key for key in ('Y', 'mask', 'tx_index', 'rx_index'))
            if (set(public.files) != public_keys or metadata['id'] != case.id
                    or not receipt['qualified'] or receipt['cohort'] != case.cohort
                    or tuple(bands) != case.frequencies
                    or metadata['fine_side'] != FINE_SIDE
                    or tuple(metadata['coarse_sides']) != VIEWS[case.scale]
                    or metadata['schedules'] != {k: list(v) for k, v in SCHEDULES[case.scale].items()}):
                raise ValueError(f'Unexpected observation schema for {case.id}')
            material = private['material_fine']
            support = private['support_fraction_fine']
            if (material.shape != (FINE_SIDE**2,) or not 3. <= material.max() <= 6.
                    or not np.isfinite(material).all() or (material < 0).any()):
                raise ValueError(f'Unexpected offline material for {case.id}')
            for side in VIEWS[case.scale]:
                for label, fine in (('material', material), ('support_fraction', support)):
                    if not np.array_equal(private[f'{label}_{side}'], track.pixel_average(fine, FINE_SIDE, side)):
                        raise ValueError(f'Incorrect area projection for {case.id}, {side}², {label}')
            band_rows = []
            for f, band_receipt in zip(case.frequencies, receipt['bands'], strict=True):
                plan = _plan(case, f)
                stamp = _stamp(f)
                plan['holdout'] = private[stamp + 'heldout_index']
                arrays = {key: private[stamp + key] for key in (
                    'clean', 'noisy', 'heldout_master_clean', 'heldout_master_noisy',
                    'source_index', 'source_relative_residual')}
                arrays['noise_sigma'] = np.asarray(bands[f]['noise_sigma'])
                actual_noise = _check_band(case, plan, arrays)
                original = band_receipt['original_acquisition']
                max_residual = float(arrays['source_relative_residual'].max())
                if (not np.array_equal(public[stamp + 'Y'], arrays['noisy'])
                        or not np.array_equal(public[stamp + 'tx_index'], plan['master_tx'])
                        or not np.array_equal(public[stamp + 'rx_index'], plan['master_rx'])
                        or not public[stamp + 'mask'].all()
                        or actual_noise != band_receipt['actual_relative_noise']
                        or max_residual != band_receipt['max_original_source_relative_residual']
                        or band_receipt['electrical'] != f or not original['qualified']):
                    raise ValueError(f'Acquisition differs from qualification for {case.id}, {f}λ')
                reused = _read_reused(case, f, plan, material)
                if reused is not None:
                    source, _ = reused
                    if not all(np.array_equal(source[key], array) for key, array in arrays.items()):
                        raise ValueError(f'Frozen Track A arrays changed for {case.id}, {f}λ')
                band_rows.append({**{key: band_receipt[key] for key in (
                    'electrical', 'origin', 'two_ka', 'n_tx', 'n_rx', 'holdout_n_tx',
                    'actual_relative_noise', 'max_original_source_relative_residual',
                    'generation_cpu_seconds', 'generation_wall_seconds')},
                    'inversion_tx': plan['master_tx'].tolist(),
                    'inversion_rx': plan['master_rx'].tolist(),
                    'offline_holdout_tx': plan['holdout'].tolist(),
                    'source_data': band_receipt.get('source_data')})
            entries.append(dict(id=case.id, cohort=case.cohort, scale=case.scale,
                                material_seed=provenance['geometry_seed'], family=provenance['family'],
                                discrete_fine_peak=float(material.max()), coarse_sides=VIEWS[case.scale],
                                bands=band_rows))
    bands = [band for row in entries for band in row['bands']]
    if len({tuple(row['material_seed']) for row in entries}) != len(entries):
        raise ValueError('A material appears under multiple case IDs')
    counts = {cohort: {scale: sum(row['cohort'] == cohort and row['scale'] == scale for row in entries)
                       for scale in VIEWS}
              for cohort in ('development', 'track_a_exposed', 'fresh')}
    noise_rates = [band['actual_relative_noise'] for band in bands]
    return dict(qualified=len(entries), expected=len(selected), missing=missing,
                qualified_bands=len(bands),
                reused_bands=sum(band['origin'] == 'track_a_frozen_exact_subset' for band in bands),
                qualified_source_rhs=sum(band['n_tx'] + band['holdout_n_tx'] for band in bands),
                counts_by_cohort_and_scale=counts,
                actual_relative_noise_range=[min(noise_rates), max(noise_rates)] if noise_rates else None,
                worst_original_relative_residual=max(
                    (band['max_original_source_relative_residual'] for band in bands), default=None),
                timing_basis='Sum of measured new forward seconds across bands, including parallel bands',
                sums={field: sum(b[field] for b in bands)
                      for field in ('generation_cpu_seconds', 'generation_wall_seconds')},
                entries=entries)


def _init_worker():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _job(arguments):
    root, case, options = arguments
    try:
        generate(root, case, **options)
    except (OSError, RuntimeError, ValueError) as error:
        track._atomic_json(root / 'failed_forward' / f'{case.id}__job.json',
                           dict(id=case.id, qualified=False, error=type(error).__name__,
                                reason=str(error)))
        print(f'FAILED {case.id}: {error}', flush=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('list', 'generate', 'audit'))
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--cohort', choices=('all', 'development', 'main', 'exposed', 'fresh'),
                        default='all')
    parser.add_argument('--case', action='append', help='Select specific IDs within the named cohort')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backend', default='scipy')
    parser.add_argument('--maxiter', type=int, default=320)
    parser.add_argument('--rhs-chunk', type=int, default=4)
    parser.add_argument('--audit-output', type=Path)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    selected = cases(args.cohort)
    if args.case:
        by_id = {case.id: case for case in selected}
        invalid = set(args.case) - by_id.keys()
        if invalid:
            parser.error(f'Unknown IDs for cohort {args.cohort}: {sorted(invalid)}')
        selected = [by_id[case_id] for case_id in dict.fromkeys(args.case)]
    if args.command == 'list':
        for case in selected:
            print(case.id, case.cohort, *case.frequencies)
        return
    if args.command == 'audit':
        result = audit_dataset(args.output, selected)
        output = args.audit_output or args.output / 'ACQUISITION_AUDIT.json'
        track._atomic_json(output, result)
        print(f'{result["qualified"]}/{result["expected"]} cases, '
              f'{result["qualified_bands"]} qualified bands: {output}')
        if result['missing'] and not args.allow_incomplete:
            raise SystemExit(1)
        return
    options = dict(device=args.device, backend=args.backend, maxiter=args.maxiter,
                   rhs_chunk=args.rhs_chunk)
    if min(args.workers, args.maxiter, args.rhs_chunk) < 1:
        parser.error('workers, maxiter and rhs-chunk must be positive')
    work = [(args.output, case, options) for case in selected]
    if args.workers == 1:
        _init_worker()
        results = [_job(job) for job in work]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as executor:
            results = list(executor.map(_job, work))
    if not all(results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
