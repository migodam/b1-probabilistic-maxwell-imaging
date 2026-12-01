"""Track A acquisition, fine scalar-TM generation and separate offline scoring data.

Only load_online() and the public model functions belong in inversion code.
Generate on the acquisition host. Transfer only online/ to the inversion process.
The deterministic material code and offline/ are for acquisition and scoring.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from math import pi
import os
from pathlib import Path
import tempfile
from time import perf_counter, process_time

import numpy as np
from scipy import fft, linalg, sparse
from scipy.special import hankel1, jv


ROOT_ENTROPY = 202611305921
ANGLE_MASTER = 1152
RECEIVER_RADIUS = 1.8
ROI_RADIUS = 0.5
DOMAIN_SIZE = 1.0
RTOL_FINE = 1e-8
STRESS_PEAKS = (8., 10., 12., 16.)
ANCHOR_SIDE = 384
COHORT_STREAMS = {'main': 1, 'contrast': 2, 'development': 3}
FAMILIES = ('multiring', 'austria_like', 'cavities', 'inhomogeneous')
ARMS = ('legacy_12x24', 'tx12_full_rx', 'below_2ka', 'at_2ka', 'above_2ka', 'compliant')
SCALES = {
    6: dict(electrical=(2., 6.), fine=256, coarse=(96, 128), compliant=(48, 64)),
    8: dict(electrical=(2.5, 8.), fine=256, coarse=(128,), compliant=(64, 72)),
    10: dict(electrical=(3., 10.), fine=384, coarse=(160, 192), compliant=(72, 96)),
}


@dataclass(frozen=True)
class BandInput:
    electrical: float
    k: float
    B: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    mask: np.ndarray
    tx_index: np.ndarray
    rx_index: np.ndarray
    tx_angles: np.ndarray
    rx_angles: np.ndarray
    rx_xy: np.ndarray
    noise_sigma: float

    @property
    def k0(self):
        return self.k

    @property
    def nt(self):
        return len(self.tx_index)

    @property
    def nr(self):
        return len(self.rx_index)


@dataclass(frozen=True)
class ScanInput:
    id: str
    side: int
    scale: int
    arm: str
    centers: np.ndarray
    radius: float
    roi_mask: np.ndarray
    low: BandInput | None
    high: BandInput
    metadata: dict
    low_side: int | None = None

    @property
    def bands(self):
        return (self.high,) if self.low is None else (self.low, self.high)


@dataclass(frozen=True)
class OfflineBand:
    electrical: float
    clean: np.ndarray
    noisy: np.ndarray
    master_tx_index: np.ndarray
    master_rx_index: np.ndarray
    y_holdout_clean: np.ndarray
    y_holdout_noisy: np.ndarray
    heldout_angles: np.ndarray
    heldout_index: np.ndarray
    rx_index: np.ndarray
    rx_angles: np.ndarray
    rx_xy: np.ndarray
    source_relative_residual: np.ndarray
    source_index: np.ndarray
    y_holdout_master_clean: np.ndarray
    y_holdout_master_noisy: np.ndarray

    def holdout_for(self, receiver_index):
        """Unseen transmitters with exactly these already observed receiver rows."""
        requested = np.asarray(receiver_index)
        if not np.isin(requested, self.master_rx_index).all():
            raise ValueError('Requested a receiver without an acquired holdout measurement')
        rows = np.searchsorted(self.master_rx_index, requested)
        return self.y_holdout_master_clean[rows], self.y_holdout_master_noisy[rows]


@dataclass(frozen=True)
class OfflineScan:
    id: str
    side: int
    material: np.ndarray
    support_fraction: np.ndarray
    low: OfflineBand
    high: OfflineBand
    provenance: dict

    @property
    def bands(self):
        return self.low, self.high


def coords(side):
    axis = (np.arange(side) + .5) * DOMAIN_SIZE / side - .5 * DOMAIN_SIZE
    y, x = np.meshgrid(axis, axis, indexing='ij')
    return np.column_stack((x.ravel(), y.ravel()))


def angles(index):
    return 2 * pi * np.asarray(index) / ANGLE_MASTER


def receiver_coordinates(rx_angles):
    return RECEIVER_RADIUS * np.column_stack((np.cos(rx_angles), np.sin(rx_angles)))


def source_matrix(centers, electrical, tx_angles):
    directions = np.column_stack((np.cos(tx_angles), np.sin(tx_angles)))
    return np.exp((2j * pi * electrical / DOMAIN_SIZE) * (centers @ directions.T))


def receiver_matrix(centers, side, electrical, rx_angles, *, row_chunk=12):
    """Finite-ring scattered-E rows for the equal-area disk-pulse current."""
    k = 2 * pi * electrical / DOMAIN_SIZE
    radius = DOMAIN_SIZE / (side * np.sqrt(pi))
    receivers = receiver_coordinates(rx_angles)
    rows = np.empty((len(receivers), len(centers)), dtype=np.complex128)
    factor = .5j * pi * k * radius * jv(1, k * radius)
    for begin in range(0, len(receivers), row_chunk):
        end = begin + row_chunk
        x, y = receivers[begin:end].T
        distance = np.hypot(x[:, None] - centers[None, :, 0],
                            y[:, None] - centers[None, :, 1])
        rows[begin:end] = factor * hankel1(0, k * distance)
    return rows


def port_model(side, electrical, tx_angles, rx_angles):
    """Return B [cells, Tx] and S [Rx, cells] at explicitly supplied angles."""
    centers = coords(side)
    return (source_matrix(centers, electrical, tx_angles),
            receiver_matrix(centers, side, electrical, rx_angles))


def make_kernel(side, electrical, *, alpha=0.):
    """R8/prior-campaign exact nonperiodic Toeplitz embedding, with disk self-term."""
    k = 2 * pi * electrical / DOMAIN_SIZE
    if alpha:
        k += 1j * alpha
    h = DOMAIN_SIZE / side
    cell_ka = k * h / np.sqrt(pi)
    diag = .5j * pi * cell_ka * hankel1(1, cell_ka) - 1
    idx = np.arange(1 - side, side)
    i, j = np.meshgrid(idx, idx, indexing='ij')
    lag = h * np.hypot(i, j)
    zero = lag == 0
    values = .5j * pi * cell_ka * jv(1, cell_ka) * hankel1(0, k * np.where(zero, 1., lag))
    values[zero] = diag
    pad = fft.next_fast_len(2 * side - 1)
    embedding = np.zeros((pad, pad), dtype=np.complex128)
    embedding[i % pad, j % pad] = values
    return embedding


def _uniform_ids(count, phase=0):
    index = (np.arange(count) * ANGLE_MASTER + count // 2) // count
    return np.sort((index + phase) % ANGLE_MASTER)


def _even_subset(pool, count):
    return pool[(np.arange(count) * len(pool) + count // 2) // count]


def _distance_ids(a, b):
    difference = np.abs(np.asarray(a)[:, None] - np.asarray(b)[None, :])
    return np.minimum(difference, ANGLE_MASTER - difference)


def _holdout(master_tx, master_rx):
    """Uniform unobserved plane waves, avoiding receiver rays and their antipodes."""
    forbidden = np.unique(np.r_[master_tx, master_rx, (master_rx + ANGLE_MASTER // 2) % ANGLE_MASTER])
    shifts = range(1, ANGLE_MASTER // 16)
    possible = [_uniform_ids(16, shift) for shift in shifts]
    result = max(possible, key=lambda ids: _distance_ids(ids, forbidden).min())
    if not _distance_ids(result, forbidden).min():
        raise ValueError('No disjoint source holdout on the angular master')
    return result


def band_plan(scale, electrical):
    """Return acquisition layouts on one exact 360-degree angular lattice."""
    ntx, nrx = SCALES[scale]['compliant']
    full_tx, full_rx = _uniform_ids(ntx), _uniform_ids(nrx, phase=3)
    legacy_tx, legacy_rx = _uniform_ids(12), _uniform_ids(24, phase=3)
    bandwidth = 2 * (2 * pi * electrical / DOMAIN_SIZE) * ROI_RADIUS
    densities = (int(np.rint(.75 * bandwidth)), int(np.rint(bandwidth)),
                 int(np.ceil(1.10 * bandwidth)))
    layouts = {
        'legacy_12x24': (legacy_tx, legacy_rx),
        'tx12_full_rx': (legacy_tx, full_rx),
        **{arm: (_even_subset(full_tx, count), full_rx)
           for arm, count in zip(ARMS[2:5], densities)},
        'compliant': (full_tx, full_rx),
    }
    tx = np.union1d(full_tx, legacy_tx)
    rx = np.union1d(full_rx, legacy_rx)
    holdout = _holdout(tx, rx)
    return dict(electrical=electrical, two_ka=bandwidth, layouts=layouts,
                master_tx=tx, master_rx=rx, holdout=holdout, holdout_rx=full_rx)


def plans():
    return {scale: dict(spec, bands=tuple(band_plan(scale, e) for e in spec['electrical']))
            for scale, spec in SCALES.items()}


def case_name(index, scale, *, cohort='main', peak=None):
    if index < 0 or scale not in SCALES or cohort not in COHORT_STREAMS:
        raise ValueError('Invalid object index, scale or cohort')
    if cohort != 'contrast':
        if peak is not None:
            raise ValueError('This cohort uses its frozen contrast assignment')
        obj = f'large_{cohort}_{index:04d}'
    else:
        if peak not in STRESS_PEAKS:
            raise ValueError(f'Use a frozen contrast sweep level {STRESS_PEAKS}')
        obj = f'large_contrast_{index:04d}_p{int(peak):02d}'
    return f'{obj}__{scale}l'


def _ellipsoid(u, v, x, y, rx, ry, power=2):
    return np.abs((u - x) / rx)**power + np.abs((v - y) / ry)**power


def _continuous(family, u, v, variation):
    if family == 'multiring':
        q = np.sqrt(_ellipsoid(u, v, 0., 0., .365, .288))
        rings = ((q < 1) & (q > (.78 + variation[0]))) * (.72 + .14*np.cos(9*u + 3*v))
        inner = ((q < .64) & (q > (.42 + variation[1]))) * (.53 + .16*np.cos(4*u - 13*v))
        core = _ellipsoid(u, v, -.026, .017, .061, .044) < 1
        return np.maximum(np.maximum(rings, inner), core)

    if family == 'austria_like':
        outer = _ellipsoid(u, v, .01, -.078, .284, .204)
        inner = _ellipsoid(u, v, .018 + variation[0], -.065, .151, .105)
        ring = (outer < 1) & (inner > 1)
        left = _ellipsoid(u, v, -.147, .177, .096 + variation[0], .093) < 1
        right = _ellipsoid(u, v, .160, .187 + variation[1], .079, .109) < 1
        return np.maximum(ring*(.78 + .14*np.sin(8*u + 4*v)), np.maximum(left, .66*right))

    if family == 'cavities':
        block = _ellipsoid(u, v, 0., 0., .279, .229, 4) < 1
        cavity = _ellipsoid(u, v, -.081, .022, .102, .123 + variation[0]) < 1
        cavity |= _ellipsoid(u, v, .131, -.061, .068 + variation[1], .082) < 1
        channel = (np.abs(u - .096) < .028) & (v < -.08) & (v > -.24)
        solid = block & ~(cavity | channel)
        inclusion = _ellipsoid(u, v, -.078, .073, .025, .040) < 1
        return np.maximum(solid*(.81 + .19*np.cos(6*u - 3*v)), .42*inclusion)

    root = np.maximum(1. - _ellipsoid(u, v, -.09, .019, .265, .238), 0.)
    east = np.maximum(1. - _ellipsoid(u, v, .124, -.029, .22, .173 + variation[0]), 0.)
    north = np.maximum(1. - _ellipsoid(u, v, .069, .151, .139 + variation[1], .151), 0.)
    variation_field = .80 + .20 * np.cos(15*u - 7*v)
    return variation_field * (.86*root**1.7 + .69*east + .34*north**1.3)


def _rasterize(side, family, shift, angle, stretch, variation, samples):
    centers = coords(side)
    offsets = (np.arange(samples) + .5) / samples / side - .5 / side
    material = np.zeros(side * side)
    occupied = np.zeros_like(material)
    c, s = np.cos(angle), np.sin(angle)
    for dy in offsets:
        for dx in offsets:
            x, y = (centers + (dx, dy)).T
            u = (c*(x - shift[0]) + s*(y - shift[1])) / stretch[0]
            v = (-s*(x - shift[0]) + c*(y - shift[1])) / stretch[1]
            level = np.where(x*x + y*y < .438**2, _continuous(family, u, v, variation), 0.)
            material += level
            occupied += level > 0.
    return material / samples**2, occupied / samples**2


@lru_cache(maxsize=64)
def _amplitude_anchor(family, shift, angle, stretch, variation, samples):
    material, _ = _rasterize(ANCHOR_SIDE, family, shift, angle, stretch, variation, samples)
    return float(material.max())


def make_material(index, side, *, cohort='main', peak=None, samples=4):
    """Project one continuously scaled shape to a specified fine TM grid."""
    if cohort not in COHORT_STREAMS or index < 0 or samples < 1:
        raise ValueError('Invalid material specification')
    seed = [ROOT_ENTROPY, COHORT_STREAMS[cohort], index]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    family = FAMILIES[index % len(FAMILIES)]
    shift = tuple(rng.uniform(-.037, .037, 2))
    angle = rng.uniform(-pi, pi)
    stretch = tuple(rng.uniform(.88, 1.12, 2))
    variation = tuple(rng.uniform(-.026, .026, 2))
    frozen_peak = 5.5 if cohort == 'development' else 3.15 + 4.70 * (((index * 5) % 12) / 11)
    target_peak = frozen_peak if peak is None else float(peak)
    shape_args = (family, shift, angle, stretch, variation, samples)
    material, occupied = _rasterize(side, *shape_args)
    normalization = material.max() if side == ANCHOR_SIDE else _amplitude_anchor(*shape_args)
    material *= target_peak / normalization
    provenance = dict(generator='large_data.make_material', exposure='new synthetic geometry',
                      cohort=cohort, geometry_seed=seed, index=index, family=family,
                      shift=shift, angle=angle, stretch=stretch,
                      variation=variation, peak=target_peak, fine_side=side,
                      discrete_fine_peak=float(material.max()), amplitude_anchor_side=ANCHOR_SIDE,
                      amplitude_anchor_raw_peak=float(normalization),
                      within_pixel_quadrature=samples, continuous_support_radius_lt=.438,
                      fine_support_radius_bound=.438 + np.sqrt(2.) / side)
    return material, occupied, provenance


def pixel_average(values, fine_side, coarse_side):
    """Area of each exact fine/coarse square overlap, including noninteger ratios."""
    fine_edges = np.arange(fine_side + 1) * coarse_side
    coarse_edges = np.arange(coarse_side + 1) * fine_side
    lo = np.maximum(coarse_edges[:-1, None], fine_edges[None, :-1])
    hi = np.minimum(coarse_edges[1:, None], fine_edges[None, 1:])
    weight = sparse.csr_matrix(np.maximum(hi - lo, 0) / fine_side)
    img = np.asarray(values).reshape(fine_side, fine_side)
    return (weight @ (weight @ img).T).T.ravel()


def _atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as file:
        tmp = Path(file.name)
        try:
            writer(file)
            file.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _atomic_npz(path, **arrays):
    _atomic(path, lambda file: np.savez_compressed(file, **arrays))


def _atomic_json(path, data):
    content = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    _atomic(path, lambda file: file.write(content))


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(val) for val in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _cpu(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _fine_band(material, fine_side, plan, *, device, method, backend, maxiter, restart, rhs_chunk,
               reduce_to_support=False):
    from large_helmholtz import FullWaveSolver

    begin, cpu_start = perf_counter(), process_time()
    e = plan['electrical']
    k = 2*pi*e / DOMAIN_SIZE
    grid = coords(fine_side)
    source_idx = np.r_[plan['master_tx'], plan['holdout']]
    kernel = make_kernel(fine_side, e)
    B = source_matrix(grid, e, angles(source_idx))
    solver = FullWaveSolver(kernel, (fine_side, fine_side), material, k=k, side_length=DOMAIN_SIZE,
                            radius=DOMAIN_SIZE/(fine_side*np.sqrt(pi)), method=method,
                            device=device, backend=backend, reduce_to_support=reduce_to_support)
    options = dict(rtol=RTOL_FINE, maxiter=maxiter, restart=restart, rhs_chunk=rhs_chunk)
    result = solver.solve_forward(B, **options)
    residual = _cpu(result.source_relative_residual)
    qualified = bool(result.converged and np.isfinite(residual).all() and (residual <= RTOL_FINE).all())
    receipt = dict(electrical=e, fine_side=fine_side, method=method,
                   device=device, backend=backend, options=options,
                   source_index=source_idx, source_relative_residual=residual,
                   source_absolute_residual=_cpu(result.source_absolute_residual),
                   source_iterations=_cpu(result.source_iterations),
                   source_converged=_cpu(result.source_converged),
                   largest_original_relative_residual=float(np.max(residual)),
                   setup=getattr(solver, 'setup_ledger', {}), solve=result.ledger,
                   qualified=qualified, wall_seconds=perf_counter()-begin,
                   cpu_seconds=process_time()-cpu_start)
    if not qualified:
        return None, _json_ready(receipt)
    projection_start, projection_cpu = perf_counter(), process_time()
    m = len(plan['master_tx'])
    current = _cpu(result.solution)
    active = material != 0
    rows = receiver_matrix(grid[active], fine_side, e, angles(plan['master_rx']))
    clean = rows @ current[active, :m]
    heldout_clean = rows @ current[active, m:]
    receipt.update(projection_wall_seconds=perf_counter()-projection_start,
                   projection_cpu_seconds=process_time()-projection_cpu,
                   wall_seconds=perf_counter()-begin, cpu_seconds=process_time()-cpu_start,
                   master_nt=m, master_nr=len(rows), heldout_nt=len(plan['holdout']),
                   heldout_nr=len(plan['holdout_rx']), heldout_master_nr=len(rows))
    arrays = dict(clean=clean, heldout_master_clean=heldout_clean,
                  source_relative_residual=residual, source_index=source_idx)
    return arrays, _json_ready(receipt)


def _layouts_json(plan):
    return {arm: {'tx': tx.tolist(), 'rx': rx.tolist()} for arm, (tx, rx) in plan['layouts'].items()}


def _unit_complex_noise(rng, shape):
    vector = rng.standard_normal(shape) + 1j*rng.standard_normal(shape)
    return vector * (np.sqrt(vector.size) / np.linalg.norm(vector))


def generate_one(output, index, scale, *, device='cuda', cohort='main', peak=None,
                 method='helmholtz9', backend='auto', maxiter=320, restart=48, rhs_chunk=4,
                 reduce_to_support=False, development_first_band=None):
    """Qualify all fine RHS before writing observations. Resume from an accepted fine band."""
    root = Path(output)
    key = case_name(index, scale, cohort=cohort, peak=peak)
    spec = SCALES[scale]
    bands_to_generate = [(scale, electrical) for electrical in spec['electrical']]
    if development_first_band is not None:
        layout_scale, electrical = development_first_band
        if cohort != 'development' or layout_scale not in SCALES or not 0 < electrical < spec['electrical'][-1]:
            raise ValueError('An alternate first acquisition band requires a development cohort and valid geometry')
        bands_to_generate[0] = (layout_scale, electrical)
    online_path, offline_path = root/'online'/f'{key}.npz', root/'offline'/f'{key}.npz'
    receipt_path = root/'forward'/f'{key}.json'
    if all(path.is_file() for path in (online_path, offline_path, receipt_path)):
        receipt = json.loads(receipt_path.read_text())
        alternate = receipt.get('development_first_band')
        if alternate != (None if development_first_band is None else list(development_first_band)):
            raise ValueError(f'{key} was already acquired under another first-band contract')
        return receipt
    generation_start, generation_cpu = perf_counter(), process_time()
    fine, coarse = spec['fine'], spec['coarse']
    m, support, provenance = make_material(index, fine, cohort=cohort, peak=peak)
    provenance.update(noise_family='circular Gaussian direction with exact master Frobenius level',
                      fine_operator='original nonperiodic R8 disk-pulse scalar TM', object_id=key.split('__')[0])
    nominal = (.06, .075, .09)[(index+scale) % 3]
    online, offline, bands, receipts, checkpoints = {}, {}, [], [], []
    for number, (layout_scale, electrical) in enumerate(bands_to_generate):
        plan = band_plan(layout_scale, electrical)
        stamp = f'b{number}_'
        checkpoint_name = str(number)
        if number == 0 and development_first_band is not None:
            checkpoint_name = f'{number}_array{layout_scale}_e{electrical:g}'
        checkpoint = root/'.fine_checkpoints'/key/f'{checkpoint_name}.npz'
        checkpoints.append(checkpoint)
        if checkpoint.is_file():
            with np.load(checkpoint, allow_pickle=False) as archive:
                receipt = json.loads(archive['metadata'].item())
                arrays = {name: archive[name] for name in archive.files if name != 'metadata'}
        else:
            arrays, receipt = _fine_band(m, fine, plan, device=device, method=method,
                                         backend=backend, maxiter=maxiter, restart=restart,
                                         rhs_chunk=rhs_chunk, reduce_to_support=reduce_to_support)
            if arrays is None:
                _atomic_json(root/'failed_forward'/f'{key}__{number}.json', receipt)
                print(f'UNQUALIFIED {key} e={electrical:g} '
                      f'residual={receipt["largest_original_relative_residual"]}', flush=True)
                return dict(id=key, qualified=False, bands=receipts + [receipt])
            _atomic_npz(checkpoint, **arrays, metadata=np.asarray(json.dumps(receipt)))
            print(f'FINE {key} e={electrical:g} {receipt["wall_seconds"]:.2f}s '
                  f'residual={receipt["largest_original_relative_residual"]:.3g}', flush=True)
        receipts.append(receipt)
        clean, retained = arrays['clean'], arrays['heldout_master_clean']
        noise_seed = [ROOT_ENTROPY, 70 + COHORT_STREAMS[cohort], index, scale, number]
        noise_rng = np.random.default_rng(np.random.SeedSequence(noise_seed))
        noise_sigma = nominal * np.linalg.norm(clean) / np.sqrt(clean.size)
        noisy = clean + noise_sigma * _unit_complex_noise(noise_rng, clean.shape)
        heldout_noisy = retained + noise_sigma * _unit_complex_noise(noise_rng, retained.shape)
        online.update({stamp+'Y': noisy, stamp+'tx_index': plan['master_tx'],
                       stamp+'rx_index': plan['master_rx'], stamp+'tx_angles': angles(plan['master_tx']),
                       stamp+'rx_angles': angles(plan['master_rx']),
                       stamp+'mask': np.ones(clean.shape, dtype=bool)})
        holdout_rows = np.searchsorted(plan['master_rx'], plan['holdout_rx'])
        offline.update({stamp+'clean': clean, stamp+'noisy': noisy,
                        stamp+'master_tx_index': plan['master_tx'], stamp+'master_rx_index': plan['master_rx'],
                        stamp+'heldout_index': plan['holdout'], stamp+'heldout_rx_index': plan['holdout_rx'],
                        stamp+'holdout_clean': retained[holdout_rows],
                        stamp+'holdout_noisy': heldout_noisy[holdout_rows],
                        stamp+'holdout_master_clean': retained,
                        stamp+'holdout_master_noisy': heldout_noisy,
                        stamp+'source_index': arrays['source_index'],
                        stamp+'source_relative_residual': arrays['source_relative_residual']})
        noise_by_arm = {}
        for arm, (tx, rx) in plan['layouts'].items():
            ix = np.ix_(np.searchsorted(plan['master_rx'], rx), np.searchsorted(plan['master_tx'], tx))
            noise_by_arm[arm] = float(np.linalg.norm((noisy-clean)[ix]) / np.linalg.norm(clean[ix]))
        provenance[stamp+'noise_seed'] = noise_seed
        provenance[stamp+'relative_noise_by_arm'] = noise_by_arm
        bands.append(dict(electrical=electrical, two_ka=plan['two_ka'], noise_sigma=float(noise_sigma),
                          layouts=_layouts_json(plan)))
        if number == 0 and development_first_band is not None:
            bands[-1]['layout_scale'] = layout_scale
    public = dict(id=key, scale=scale, fine_side=fine, coarse_sides=list(coarse), bands=bands,
                  angular_master_count=ANGLE_MASTER, domain_size=DOMAIN_SIZE, receiver_radius=RECEIVER_RADIUS,
                  roi_radius=ROI_RADIUS, nominal_noise=nominal, polarization='2D scalar TM',
                  array='full circle plane-wave Tx and finite-ring scattered-field Rx')
    for side in coarse:
        centers = coords(side)
        online[f'centers_{side}'] = centers
        online[f'roi_mask_{side}'] = np.sum(centers**2, axis=1) <= ROI_RADIUS**2
        online[f'radius_{side}'] = np.asarray(DOMAIN_SIZE/(side*np.sqrt(pi)))
        offline[f'material_{side}'] = pixel_average(m, fine, side)
        offline[f'support_fraction_{side}'] = pixel_average(support, fine, side)
    _atomic_npz(online_path, **online, metadata=np.asarray(json.dumps(public)))
    _atomic_npz(offline_path, **offline, material_fine=m, support_fraction_fine=support,
                metadata=np.asarray(json.dumps(provenance)), bands=np.asarray(json.dumps(bands)))
    receipt = dict(id=key, qualified=True, public_observation=str(online_path), offline_truth=str(offline_path),
                   bands=receipts, elapsed_wall_seconds=perf_counter()-generation_start,
                   elapsed_cpu_seconds=process_time()-generation_cpu)
    if development_first_band is not None:
        receipt['development_first_band'] = list(development_first_band)
    _atomic_json(receipt_path, receipt)
    for checkpoint in checkpoints:
        checkpoint.unlink(missing_ok=True)
    print(f'GENERATED {key} {receipt["elapsed_wall_seconds"]:.2f}s', flush=True)
    return receipt


def load_online(output, case_id, side, arm='compliant', *, include_low=True,
                low_points_per_wavelength=None, low_arm=None):
    """Load only this arm, and open the low-band measurements only for continuation."""
    root = Path(output)
    low_arm = arm if low_arm is None else low_arm
    if Path(case_id).name != case_id or arm not in ARMS or low_arm not in ARMS:
        raise ValueError('Invalid observation identifier or arm')
    scans = [None, None]
    low_side = side if include_low else None
    with np.load(root/'online'/f'{case_id}.npz', allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].item())
        if side not in metadata['coarse_sides']:
            raise ValueError(f'{side} is not a declared coarse grid for {case_id}')
        centers = archive[f'centers_{side}']
        radius = archive[f'radius_{side}'].item()
        roi_mask = archive[f'roi_mask_{side}']
        for number in (0, 1) if include_low else (1,):
            band = metadata['bands'][number]
            stamp = f'b{number}_'
            layout = low_arm if number == 0 else arm
            tx, rx = (np.array(band['layouts'][layout][label]) for label in ('tx', 'rx'))
            i_tx = np.searchsorted(archive[stamp+'tx_index'], tx)
            i_rx = np.searchsorted(archive[stamp+'rx_index'], rx)
            sl = np.ix_(i_rx, i_tx)
            atx, arx = archive[stamp+'tx_angles'][i_tx], archive[stamp+'rx_angles'][i_rx]
            if number == 0 and low_points_per_wavelength is not None:
                low_side = min(side, int(np.ceil(low_points_per_wavelength*band['electrical'])))
                if low_side < 2:
                    raise ValueError('Low grid must contain at least two cells per side')
            band_side = low_side if number == 0 else side
            band_centers = centers if band_side == side else coords(band_side)
            B = source_matrix(band_centers, band['electrical'], atx)
            S = receiver_matrix(band_centers, band_side, band['electrical'], arx)
            scans[number] = BandInput(band['electrical'], 2*pi*band['electrical']/DOMAIN_SIZE,
                                      B, S, archive[stamp+'Y'][sl], archive[stamp+'mask'][sl],
                                      tx, rx, atx, arx, receiver_coordinates(arx), band['noise_sigma'])
    filtered = dict(metadata, bands=[
        dict(band, layouts={layout: band['layouts'][layout]})
        for band,layout in zip(metadata['bands'], (low_arm,arm), strict=True)
    ], low_layout=low_arm if include_low else None)
    return ScanInput(case_id, side, metadata['scale'], arm, centers, radius, roi_mask, *scans, filtered, low_side)


def load_offline(output, case_id, side):
    """Scoring process only. Read after online predictions are immutable."""
    if Path(case_id).name != case_id:
        raise ValueError('Invalid observation identifier')
    path = Path(output) / 'offline' / f'{case_id}.npz'
    with np.load(path, allow_pickle=False) as archive:
        provenance = json.loads(archive['metadata'].item())
        label = 'fine' if side == provenance['fine_side'] else str(side)
        scans = []
        for number, band in enumerate(json.loads(archive['bands'].item())):
            stamp = f'b{number}_'
            def read(name):
                return archive[stamp+name]
            tx, rx = read('heldout_index'), read('heldout_rx_index')
            arx = angles(rx)
            scans.append(OfflineBand(band['electrical'], read('clean'), read('noisy'),
                                     read('master_tx_index'), read('master_rx_index'),
                                     read('holdout_clean'), read('holdout_noisy'), angles(tx), tx,
                                     rx, arx, receiver_coordinates(arx),
                                     read('source_relative_residual'), read('source_index'),
                                     read('holdout_master_clean'), read('holdout_master_noisy')))
        return OfflineScan(case_id, side, archive[f'material_{label}'],
                           archive[f'support_fraction_{label}'], *scans, provenance)


def _coverage(matrix, reference):
    u, s, _ = linalg.svd(matrix, full_matrices=False, check_finite=False)
    keep = s > 1e-8*s[0]
    projected = u[:, keep].conj().T @ reference
    return dict(retained_energy_fraction=float(np.linalg.norm(projected)**2 / np.linalg.norm(reference)**2),
                rank=int(keep.sum()), smallest_over_largest=float(s[-1]/s[0]))


def _angular_gap(index):
    increments = np.diff(np.r_[index, index[0]+ANGLE_MASTER])
    return [float(np.min(increments)*360/ANGLE_MASTER), float(np.max(increments)*360/ANGLE_MASTER)]


def measure_spans(*, side=64, reference_count=144):
    """Original ROI energy-coverage diagnostic, now with the declared enclosing disk."""
    grid = coords(side)
    disk = grid[np.sum(grid**2, axis=1) <= ROI_RADIUS**2]
    rows = []
    for scale, spec in SCALES.items():
        for e in spec['electrical']:
            plan = band_plan(scale, e)
            b_ref = source_matrix(disk, e, angles(_uniform_ids(reference_count)))
            s_ref = receiver_matrix(disk, side, e, angles(_uniform_ids(reference_count, phase=3))).T
            src = source_matrix(disk, e, angles(plan['master_tx']))
            rec = receiver_matrix(disk, side, e, angles(plan['master_rx'])).T
            cached = {}
            for arm, (tx, rx) in plan['layouts'].items():
                by_port = []
                for label, idx, master, matrix, reference in (
                    ('tx', tx, plan['master_tx'], src, b_ref),
                    ('rx', rx, plan['master_rx'], rec, s_ref),
                ):
                    key = (label, tuple(idx))
                    if key not in cached:
                        cached[key] = _coverage(matrix[:, np.searchsorted(master, idx)], reference)
                    by_port.append(dict(cached[key], count=len(idx), index=idx.tolist(),
                                        angles_rad=angles(idx).tolist(), min_max_gap_deg=_angular_gap(idx)))
                rows.append(dict(scale=scale, electrical=e, arm=arm, two_ka=plan['two_ka'],
                                 tx_over_two_ka=len(tx)/plan['two_ka'], tx=by_port[0], rx=by_port[1]))
    return dict(scope=f'{side}x{side} cell centers within the r=0.5L disk',
                reference_count=reference_count, reference='uniform full circle on the same continuous geometry',
                relative_singular_cut=1e-8, truth_read=False, rows=rows)


def _indices(text):
    output = []
    for part in text.split(','):
        if ':' in part:
            begin, end = (int(n) for n in part.split(':'))
            output.extend(range(begin, end))
        else:
            output.append(int(part))
    return list(dict.fromkeys(output))


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='task', required=True)
    gen = sub.add_parser('generate')
    gen.add_argument('--output', type=Path, required=True)
    gen.add_argument('--indices', help='Comma-separated IDs or start:end ranges')
    gen.add_argument('--scales', default='6,8,10')
    gen.add_argument('--cohort', choices=tuple(COHORT_STREAMS), default='main')
    gen.add_argument('--peaks', default=','.join(str(int(p)) for p in STRESS_PEAKS))
    gen.add_argument('--device', default='cuda')
    gen.add_argument('--method', default='helmholtz9')
    gen.add_argument('--backend', default='auto')
    gen.add_argument('--maxiter', type=int, default=320)
    gen.add_argument('--restart', type=int, default=48)
    gen.add_argument('--rhs-chunk', type=int, default=4)
    gen.add_argument('--reduce-to-support', action='store_true',
                     help='Use exact support elimination in the fine forward solver, with original qualification')
    gen.add_argument('--manifest-name')
    span = sub.add_parser('spans')
    span.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.task == 'spans':
        _atomic_json(args.out, measure_spans())
        return
    cohort_default = {'main': '0:12', 'development': '0', 'contrast': '0:4'}
    index = _indices(args.indices or cohort_default[args.cohort])
    scales = _indices(args.scales)
    peaks = [float(p) for p in args.peaks.split(',')] if args.cohort == 'contrast' else [None]
    entries = []
    for i in index:
        for scale in scales:
            for peak in peaks:
                try:
                    receipt = generate_one(args.output, i, scale, cohort=args.cohort, peak=peak,
                                           device=args.device, method=args.method, backend=args.backend,
                                           maxiter=args.maxiter, restart=args.restart, rhs_chunk=args.rhs_chunk,
                                           reduce_to_support=args.reduce_to_support)
                except RuntimeError as error:
                    key = case_name(i, scale, cohort=args.cohort, peak=peak)
                    receipt = dict(id=key, qualified=False, error=str(error))
                    _atomic_json(args.output/'failed_forward'/f'{key}__runtime.json', receipt)
                    print(f'FAILED {key}: {error}', flush=True)
                entries.append({key: receipt[key] for key in ('id', 'qualified')})
    name = args.manifest_name or (
        f'manifest_{args.cohort}_i{"-".join(map(str,index))}_s{"-".join(map(str,scales))}.json'
    )
    if Path(name).name != name or not name.endswith('.json'):
        raise ValueError('Manifest must be a JSON filename inside the output directory')
    _atomic_json(args.output/name, dict(cohort=args.cohort, entries=entries))
    if not all(e['qualified'] for e in entries):
        raise SystemExit(1)


if __name__ == '__main__':
    _main()
