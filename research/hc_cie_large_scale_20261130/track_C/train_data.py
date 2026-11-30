"""Independent analytic specimens and verified synthetic scalar-TM acquisitions.

Only this module's procedural specimens are used. The command does not need or
open any evaluation archive. Each cached view is a clean physical acquisition.
Training batches draw their own disjoint observation and target masks, complex
gain, and noise. Validation draws are fixed across epochs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from os import replace
from pathlib import Path
from time import perf_counter, process_time
import json

import numpy as np
from scipy import fft, linalg
from scipy.special import hankel1, jv


SCHEMA = "track_c_independent_tm_v1"
SEED = 206826147905
ROLE_SEEDS = {"train": 7151, "validation": 9349}
GRIDS = (24, 32, 40)
FINE_GRIDS = {24: 40, 32: 52, 40: 64}
FAMILY_NAMES = (
    "single_inhomogeneous", "two_touching", "asymmetric_void", "three_separate",
    "nested_materials", "cut_body", "nonconvex_multibody", "smooth_supported",
)


def seeded(role, index, stream, serial=0):
    key = [SEED, ROLE_SEEDS[role], index, stream, serial]
    return np.random.default_rng(np.random.SeedSequence(key)), key


def cell_centers(side, width):
    ax = (np.arange(side) + 0.5) * (width / side) - width / 2
    y, x = np.meshgrid(ax, ax, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def _rotation(angle):
    s, c = np.sin(angle), np.cos(angle)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Primitive:
    x: float
    y: float
    rx: float
    ry: float
    rotation: float
    contrast: float
    exponent: float
    lobes: int
    ripple: float
    phase: float

    def distance(self, points):
        xy = (points - (self.x, self.y)) @ _rotation(self.rotation)
        u, v = (xy / (self.rx, self.ry)).T
        distance = (abs(u)**self.exponent + abs(v)**self.exponent)**(1 / self.exponent)
        theta = np.arctan2(v, u)
        return distance / (1 + self.ripple * np.cos(self.lobes * theta + self.phase))


def _primitive(rng, offset, axis, contrast):
    return Primitive(*offset, *axis, rng.uniform(-np.pi, np.pi), contrast,
                     rng.uniform(1.55, 4.2), int(rng.integers(2, 6)),
                     rng.uniform(0.035, 0.17), rng.uniform(-np.pi, np.pi))


def material_parameters(role, index):
    rng, key = seeded(role, index, 1)
    family = index % len(FAMILY_NAMES)
    scale = rng.choice([0, 1, 2], p=[.53, .31, .16])
    contrast = rng.uniform(*[(0.7, 4.2), (4.2, 10.0), (10.0, 17.6)][scale])
    tx, ty = rng.uniform(-.085, .085, 2)
    rx, ry = rng.uniform(.13, .256, 2)
    p = _primitive(rng, (tx, ty), (rx, ry), contrast)
    directions = rng.uniform(-np.pi, np.pi)
    tangent, normal = _rotation(directions)
    smear = rng.uniform(.10, .17)
    if family == 1:
        q = _primitive(rng, np.array([tx, ty]) + smear*tangent,
                       (.7*rx, .73*ry), contrast*rng.uniform(.51, .85))
        return family, [p, q], key
    if family in (2, 4, 5):
        qx, qy = np.array([tx, ty]) + (.1 if family == 5 else .025)*normal
        magnitude = contrast*rng.uniform(.21, .64) if family == 4 else 0.0
        axis = (.59*rx, .54*ry) if family in (2, 4) else (.43*rx, .91*ry)
        return family, [p, _primitive(rng, (qx, qy), axis, magnitude)], key
    if family in (3, 6):
        pivot = rng.uniform(-np.pi, np.pi)
        slots = np.arange(3) * 2*np.pi/3 + pivot + rng.uniform(-.24, .24, 3)
        reach = rng.uniform(.13, .235, 3) if family == 3 else rng.uniform(.095, .203, 3)
        locs = np.column_stack((np.cos(slots), np.sin(slots)))*reach[:, None] + [tx, ty]
        axes = rng.uniform(.055, .115, (3, 2)) if family == 3 else rng.uniform(.077, .142, (3, 2))
        levels = contrast*rng.uniform(.36, 1., 3)
        return family, [_primitive(rng, xy, ax, a) for xy, ax, a in zip(locs, axes, levels, strict=True)], key
    return family, [p], key


def raster_material(side, family, primitives, samples=4):
    grid = cell_centers(side, 1.)
    offset = (np.arange(samples) + .5 - samples/2) / (samples*side)
    dy, dx = np.meshgrid(offset, offset, indexing="ij")
    points = (grid[:, None, :] + np.column_stack((dx.ravel(), dy.ravel()))).reshape(-1, 2)
    p = primitives[0]
    radial = p.distance(points)
    body = radial < 1.
    if family == 0:
        contrast = p.contrast * body * (.63 + .37*np.sin(17*points[:, 0] + 11*points[:, 1])**2)
    elif family == 7:
        contrast = p.contrast * np.maximum(1. - radial**2, 0.)**1.15
    elif family in (2, 4, 5):
        sub = primitives[1]
        contrast = body * np.where(sub.distance(points) < 1., sub.contrast, p.contrast)
    else:
        contrast = p.contrast * body
        for q in primitives[1:]:
            contrast = np.maximum(contrast, q.contrast * (q.distance(points) < 1.))
    return contrast.reshape(side, side, samples*samples).mean(axis=-1)


def _ring(rng, count, seam, radius):
    pitch = 2*np.pi/count
    ang = (np.arange(count) + rng.uniform(-.32, .32, count))*pitch + seam
    r = radius * rng.uniform(.87, 1.15, count)
    return np.column_stack((r*np.cos(ang), r*np.sin(ang)))


def _line(rng, count, angle, distance, shift, length):
    t = np.linspace(-length/2, length/2, count) + shift
    t += rng.uniform(-.25, .25, count) * (length/count)
    d = distance + rng.uniform(-.055, .055, count)
    return np.column_stack((t, d)) @ _rotation(angle).T


def acquisition_parameters(role, index, view):
    rng, key = seeded(role, index, 2, view)
    # Grid stratification is independent of material family and index modulus.
    side = GRIDS[int(rng.integers(len(GRIDS)))]
    cross_grid = bool(rng.random() < .52)
    fine = FINE_GRIDS[side] if cross_grid else side
    width = float(np.exp(rng.uniform(np.log(.09), np.log(1.65))))
    waves = float(rng.uniform(.58, 6.25))
    count_tx = int(rng.choice((8, 10, 12, 14, 16, 19)))
    count_rx = int(rng.choice((18, 22, 26, 32, 39, 48)))
    tx_type = rng.choice(["plane", "point"], p=[.41, .59])
    arrangement = rng.choice(["arc", "line_to_arc", "line_same", "line_opposite"],
                             p=[.72, .09, .095, .095])
    axis = rng.uniform(-np.pi, np.pi)
    seam = rng.uniform(-np.pi, np.pi)
    if arrangement == "arc":
        tx_geo = _ring(rng, count_tx, axis, rng.uniform(.96, 5.1))
        rx_geo = _ring(rng, count_rx, seam, rng.uniform(.98, 5.35))
    else:
        tx_type = "point"
        tx_geo = _line(rng, count_tx, axis, rng.uniform(1.02, 2.46),
                       rng.uniform(-.19, .19), rng.uniform(1.52, 3.33))
        if arrangement == "line_to_arc":
            rx_geo = _ring(rng, count_rx, seam, rng.uniform(1.04, 3.55))
        else:
            position = 0 if arrangement == "line_same" else np.pi
            rx_geo = _line(rng, count_rx, axis + position + rng.uniform(-.15, .15),
                           rng.uniform(.99, 2.66), rng.uniform(-.12, .12), rng.uniform(1.49, 3.6))
    radius = np.linalg.norm(tx_geo, axis=1)
    if tx_type == "plane":
        tx_geo = tx_geo / radius[:, None]
    else:
        delta = np.linalg.norm(rx_geo[:, None, :] - tx_geo[None, :, :], axis=2)
        if np.min(delta) <= 1e-7:
            raise RuntimeError("Matched TX/RX coordinates require reciprocal-orbit separation")
        tx_geo *= width
    k0 = 2*np.pi*waves/width
    return side, fine, width, k0, tx_type, arrangement, tx_geo, rx_geo*width, key


def tm_kernel(side, width, k0):
    h = width / side
    radius = h / np.sqrt(np.pi)
    pad = fft.next_fast_len(2*side - 1)
    lag = np.arange(1-side, side)
    lag_y, lag_x = np.meshgrid(lag, lag, indexing="ij")
    distance = np.hypot(lag_x, lag_y) * h
    diagonal = distance == 0
    z = k0 * radius
    lag_values = .5j*np.pi*z*jv(1, z)*hankel1(0, k0*np.where(diagonal, h, distance))
    lag_values[diagonal] = .5j*np.pi*z*hankel1(1, z) - 1.
    kernel = np.zeros((pad, pad), dtype=np.complex128)
    kernel[lag_y % pad, lag_x % pad] = lag_values
    return kernel


def tm_ports(side, width, k0, tx_type, tx_geo, rx_geo):
    cells = cell_centers(side, width)
    if tx_type == "plane":
        B = np.exp(1j*k0*(cells @ tx_geo.T))
    else:
        # A common choice of per-antenna source units: unit incident field
        # at the ROI center. The same source calibration is used on both grids.
        z0 = k0*np.linalg.norm(tx_geo, axis=1)
        lengths = np.linalg.norm(cells[:, None, :] - tx_geo[None, :, :], axis=2)
        B = hankel1(0, k0*lengths) / hankel1(0, z0)[None, :]
    lengths = np.linalg.norm(rx_geo[:, None, :] - cells[None, :, :], axis=2)
    z = k0*width/(side*np.sqrt(np.pi))
    S = .5j*np.pi*z*jv(1, z)*hankel1(0, k0*lengths)
    return B, S


def true_forward(material, B, S, kernel):
    """Solve physical (I-chi*G)J=chi*B on support, then verify on the full grid."""
    started, cpu = perf_counter(), process_time()
    side = material.shape[0]
    flat = material.ravel()
    support = np.flatnonzero(flat)
    if not support.size:
        raise ValueError("Empty procedural material")
    row, col = support // side, support % side
    m = flat[support]
    dy = (row[:, None] - row[None, :]) % kernel.shape[0]
    dx = (col[:, None] - col[None, :]) % kernel.shape[1]
    matrix = -m[:, None] * kernel[dy, dx]
    matrix.flat[::len(support)+1] += 1
    factors = linalg.lu_factor(matrix, overwrite_a=True, check_finite=False)
    current = np.zeros_like(B)
    current[support, :] = linalg.lu_solve(factors, m[:, None]*B[support, :], check_finite=False)
    spectrum = fft.fftn(kernel)
    source_images = current.T.reshape((B.shape[1], side, side))
    current_transform = fft.fftn(source_images, s=kernel.shape, axes=(-2, -1))
    interactions = fft.ifftn(current_transform * spectrum, axes=(-2, -1))[:, :side, :side]
    fields = B + interactions.reshape(B.shape[1], -1).T
    state_defect = current-flat[:, None]*fields
    drive = np.linalg.norm(flat[:, None]*B, axis=0)
    relative = np.linalg.norm(state_defect, axis=0) / np.maximum(1e-24, drive)
    max_residual = float(np.max(relative))
    qualified = np.isfinite(max_residual) and max_residual <= 1e-8
    receipt = {
        "qualified": bool(qualified), "max_state_residual": max_residual,
        "support_cells": len(support), "physical_lu": 1, "physical_rhs": B.shape[1],
        "audit_fft_transforms": 1+B.shape[1], "audit_ifft_transforms": B.shape[1],
        "cpu_s": process_time()-cpu, "wall_s": perf_counter()-started,
    }
    if not qualified:
        raise RuntimeError(f"Independent synthetic forward failed original-equation audit: {receipt}")
    return S @ current, receipt


def _case_path(directory, role, index, view):
    return Path(directory) / role / f"material_{index:05d}" / f"view_{view:02d}.npz"


def cache_view(directory, role, index, view):
    path = _case_path(directory, role, index, view)
    if path.exists():
        with np.load(path, allow_pickle=False) as npz:
            record = json.loads(npz["metadata"].item())
        if (record["schema"], record["role"], record["index"], record["view"]) != (SCHEMA, role, index, view):
            raise ValueError(f"Unrelated acquisition cache: {path}")
        return record
    started, cpu = perf_counter(), process_time()
    family, primitives, material_seed = material_parameters(role, index)
    side, fine, width, k0, tx_type, arrangement, tx_geo, rx_geo, acq_seed = acquisition_parameters(role, index, view)
    chi = raster_material(side, family, primitives)
    chi_fine = chi if fine == side else raster_material(fine, family, primitives)
    B, S = tm_ports(side, width, k0, tx_type, tx_geo, rx_geo)
    kernel = tm_kernel(side, width, k0)
    if fine == side:
        clean, solve_receipt = true_forward(chi, B, S, kernel)
    else:
        B_fine, S_fine = tm_ports(fine, width, k0, tx_type, tx_geo, rx_geo)
        kernel_fine = tm_kernel(fine, width, k0)
        clean, solve_receipt = true_forward(chi_fine, B_fine, S_fine, kernel_fine)
    if not np.isfinite(clean).all() or np.linalg.norm(clean) <= 1e-12:
        raise RuntimeError(f"Bad physical response at {role} material {index}, view {view}")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        schema=SCHEMA, role=role, index=index, view=view,
        material_id=f"vl_train_v1_{role}_{index:05d}",
        family=FAMILY_NAMES[family], material_seed=material_seed, acquisition_seed=acq_seed,
        side=side, forward_side=fine, width_m=width, k0=k0, k0L=k0*width,
        radius=width/(np.sqrt(np.pi)*side), elementary_k0_cell=k0*width/side,
        source_type=tx_type, arrangement=arrangement, tx_total=B.shape[1], rx_total=S.shape[0],
        matrix_B_shape=list(B.shape), matrix_S_shape=list(S.shape),
        forward=solve_receipt, generation_wall_s=perf_counter()-started,
        generation_cpu_s=process_time()-cpu,
    )
    # Cast only after the qualified double-precision fine forward is computed.
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, B=B.astype(np.complex64), S=S.astype(np.complex64),
             Y_clean=clean.astype(np.complex64), kernel=kernel.astype(np.complex64),
             chi=chi.astype(np.float32), centers=cell_centers(side, width), tx_geo=tx_geo, rx_geo=rx_geo,
             metadata=json.dumps(record))
    replace(tmp, path)
    return record


def _draw_source_subset(rng, count, mode, tx_geo):
    number_held = max(2, int(round(rng.uniform(.20, .36)*count)))
    az = np.arctan2(tx_geo[:, 1], tx_geo[:, 0])
    order = np.argsort(az)
    if mode == "interleaved":
        start = int(rng.integers(count))
        omit = np.roll(order, start)[np.linspace(0, count, number_held, endpoint=False, dtype=int)]
    elif rng.random() < .31:
        omit = np.roll(order, int(rng.integers(count)))[:number_held]
    else:
        omit = rng.choice(count, size=number_held, replace=False)
    seen = np.ones(count, dtype=bool)
    seen[omit] = False
    return seen


def _draw_receiver_subset(rng, mode, rx_geo):
    count = len(rx_geo)
    seen = np.ones(count, dtype=bool)
    number_held = max(2, int(round(rng.uniform(.10, .25)*count)))
    if mode in ("half", "arc120"):
        center = rng.uniform(-np.pi, np.pi)
        aperture = rng.uniform(150., 210.) if mode == "half" else rng.uniform(105., 139.)
        phase = np.arctan2(rx_geo[:, 1], rx_geo[:, 0]) - center
        local = abs(np.arctan2(np.sin(phase), np.cos(phase)))
        seen = local <= np.deg2rad(aperture/2)
        closest_six = np.argsort(local)[:6]
        seen[closest_six] = True
    elif mode == "interleaved":
        order = np.argsort(np.arctan2(rx_geo[:, 1], rx_geo[:, 0]))
        om = np.roll(order, int(rng.integers(count)))[::2]
        seen[om] = False
    else:
        seen[rng.choice(count, size=number_held, replace=False)] = False
    return seen


def augment_measurements(clean, tx_geo, rx_geo, record, epoch):
    # Separate sources and receivers as axes before applying source-specific
    # dropout. All other available pairs remain explicit prediction targets.
    rng, noise_seed = seeded(record["role"], record["index"], 3+record["view"], epoch)
    if record["arrangement"] in ("arc", "line_to_arc"):
        mode = rng.choice(["full", "half", "arc120", "interleaved", "dropout"])
    else:
        mode = rng.choice(["full", "interleaved", "dropout"])
    seen_tx = _draw_source_subset(rng, clean.shape[1], mode, tx_geo)
    seen_rx = _draw_receiver_subset(rng, mode, rx_geo)
    eligible = seen_rx[:, None] & seen_tx[None, :]
    mask = eligible.copy()
    if mode == "dropout":
        mask &= rng.random(clean.shape) >= rng.uniform(.18, .44)
        # The compact acquisition always contains genuine data on each of its
        # source and receiver indices. Restoration is only inside eligible.
        for j in np.flatnonzero(seen_tx & ~mask.any(axis=0)):
            mask[rng.choice(np.flatnonzero(seen_rx)), j] = True
        for i in np.flatnonzero(seen_rx & ~mask.any(axis=1)):
            mask[i, rng.choice(np.flatnonzero(seen_tx))] = True
    held_source = np.broadcast_to(~seen_tx, clean.shape).copy()
    held_receiver = ~seen_rx[:, None] & seen_tx[None, :]
    pair_dropout = eligible & ~mask
    frac = float(rng.uniform(.01, .25))
    amplitude, phase = float(rng.uniform(.95, 1.05)), float(rng.uniform(-.10, .10))
    calibrated = (amplitude*np.exp(1j*phase))*clean
    random_noise = rng.standard_normal(clean.shape) + 1j*rng.standard_normal(clean.shape)
    random_noise *= frac * np.linalg.norm(calibrated[mask]) / np.linalg.norm(random_noise[mask])
    target = (calibrated+random_noise).astype(np.complex64)
    return dict(
        Y=np.where(mask, target, 0), mask=mask, Y_target=target,
        target_mask=np.ones_like(mask), held_source_mask=held_source,
        held_receiver_mask=held_receiver, missing_pair_mask=pair_dropout,
        source_seen=seen_tx, receiver_seen=seen_rx,
        receiver_pattern=str(mode), noise_ratio=frac, amplitude=amplitude,
        phase_rad=phase, augmentation_seed=noise_seed,
    )


class SyntheticDataset:
    """Cached physics with new observation draws each training epoch."""

    def __init__(self, directory, role, count, *, views=1, offset=0):
        if role not in ROLE_SEEDS:
            raise ValueError(f"Unknown split: {role}")
        if count < 1 or views < 1 or offset < 0:
            raise ValueError("Need positive material and view counts and a nonnegative offset")
        self.directory = Path(directory)
        self.role, self.count, self.views, self.offset = role, count, views, offset
        self.epoch = 0

    def set_epoch(self, epoch):
        if epoch < 0:
            raise ValueError("Epoch must be nonnegative")
        self.epoch = epoch if self.role == "train" else 0

    def __len__(self):
        return self.count

    def view_number(self, index):
        initial, _ = seeded(self.role, self.offset+index, 829)
        return int((initial.integers(self.views) + self.epoch) % self.views)

    def side(self, index):
        rng, _ = seeded(self.role, self.offset+index, 2, self.view_number(index))
        return GRIDS[int(rng.integers(len(GRIDS)))]

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(f"Index {index} outside {self.role} material roster")
        physical_index = self.offset+index
        view = self.view_number(index)
        path = _case_path(self.directory, self.role, physical_index, view)
        with np.load(path, allow_pickle=False) as cached:
            record = json.loads(cached["metadata"].item())
            if (record["schema"], record["role"], record["index"], record["view"]) != (
                    SCHEMA, self.role, physical_index, view):
                raise ValueError(f"Unexpected independent acquisition: {path}")
            B, S, kernel, chi, centers = (cached[key] for key in ("B", "S", "kernel", "chi", "centers"))
            obs = augment_measurements(cached["Y_clean"], cached["tx_geo"], cached["rx_geo"], record, self.epoch)
        tx, rx = obs["source_seen"], obs["receiver_seen"]
        meta = dict(record, **{key: obs.pop(key) for key in (
            "receiver_pattern", "noise_ratio", "amplitude", "phase_rad", "augmentation_seed")})
        return dict(
            B=B, S=S, kernel=kernel, chi=chi, centers=centers,
            radius=record["radius"], k0=record["k0"], meta=meta,
            B_input=B[:, tx], S_input=S[rx, :],
            Y_input=obs["Y"][np.ix_(rx, tx)], mask_input=obs["mask"][np.ix_(rx, tx)],
            **obs,
        )


def _padded(items, key):
    values = [row[key] for row in items]
    sizes = tuple(max(x.shape[d] for x in values) for d in range(values[0].ndim))
    result = np.zeros((len(values), *sizes), dtype=values[0].dtype)
    for i, array in enumerate(values):
        result[(i, *(slice(0, d) for d in array.shape))] = array
    return result


def collate_samples(items):
    """Pad transmitter/receiver dimensions only. Group batches by dataset.side."""
    if not items or any(row["chi"].shape != items[0]["chi"].shape for row in items):
        raise ValueError("The collate batch must have a common inversion grid")
    keys = ("B", "S", "Y", "mask", "B_input", "S_input", "Y_input", "mask_input",
            "Y_target", "target_mask", "held_source_mask", "held_receiver_mask",
            "missing_pair_mask", "source_seen", "receiver_seen")
    batch = {key: _padded(items, key) for key in keys}
    batch.update({key: np.stack([row[key] for row in items]) for key in
                  ("kernel", "chi", "centers", "radius", "k0")})
    batch["meta"] = [row["meta"] for row in items]
    return batch


def _cache_worker(arguments):
    return cache_view(*arguments)


def prepare(directory, split_counts, *, views=1, workers=1, offset=0, names=("train", "validation")):
    started = perf_counter()
    directory = Path(directory)
    if workers < 1 or views < 1 or offset < 0:
        raise ValueError("workers and views must be positive and offset must be nonnegative")
    counts = {role: split_counts[role] for role in names}
    if any(value < 0 for value in counts.values()) or not sum(counts.values()):
        raise ValueError("Need at least one nonempty split with nonnegative counts")
    jobs = [(directory, role, index, view) for role, count in counts.items()
            for index in range(offset, offset+count) for view in range(views)]
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        iterator = pool.map(_cache_worker, jobs, chunksize=4) if pool else map(_cache_worker, jobs)
        records = []
        for completed, record in enumerate(iterator, 1):
            records.append(record)
            if completed % 64 == 0 or completed == len(jobs):
                elapsed = perf_counter()-started
                print(f"{completed}/{len(jobs)} qualified independent acquisitions ({elapsed:.1f} s)", flush=True)
    finally:
        if pool:
            pool.shutdown()
    folds = {}
    for role in names:
        rows = [r for r in records if r["role"] == role]
        if not rows:
            continue
        folds[role] = {
            "unique_materials": len({r["material_id"] for r in rows}),
            "views": len(rows), "cross_grid_views": sum(r["side"] != r["forward_side"] for r in rows),
            "inverse_side_views": dict(Counter(str(r["side"]) for r in rows)),
            "families": dict(Counter(r["family"] for r in rows)),
            "source_types": dict(Counter(r["source_type"] for r in rows)),
            "ray_geometries": dict(Counter(r["arrangement"] for r in rows)),
            "k0L_minmax": [min(r["k0L"] for r in rows), max(r["k0L"] for r in rows)],
            "max_state_residual": max(r["forward"]["max_state_residual"] for r in rows),
            "cached_production_cpu_s": sum(r["generation_cpu_s"] for r in rows),
        }
    manifest = dict(
        schema=SCHEMA, seed=SEED, splits=ROLE_SEEDS, offset=offset, counts=counts, views=views,
        generator_file=Path(__file__).name, external_datasets_read=[],
        materials="Eight continuous procedural families. Each role and material index has a separate seed; views share only their own material.",
        mask_distribution="full with held ports, 150–210 deg, 105–139 deg, alternating and per-channel dropout; TX unseen ~20–36%, interleaved/continuous/random",
        noise_distribution="1%–25% complex Gaussian realized norm relative to calibrated observed signal",
        calibration_distribution="shared global gain amplitude 0.95–1.05 and phase −0.10 to 0.10 rad",
        training_epoch_policy="new subset, mask, noise, and instrumental gain for each material at every epoch; cached view number rotates when views>1",
        validation_epoch_policy="fixed view and observations (epoch 0)",
        qualification="complex128 supported LU; max original physical equation residual ≤ 1e-8 across all sources before complex64 storage",
        preparation_wall_s=perf_counter()-started, folds=folds, records=records,
    )
    directory.mkdir(parents=True, exist_ok=True)
    output_file = directory / "MANIFEST.json"
    temporary = output_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
    replace(temporary, output_file)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--train-count", type=int, default=1536)
    parser.add_argument("--validation-count", type=int, default=192)
    parser.add_argument("--views", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    prepare(args.directory, {"train": args.train_count, "validation": args.validation_count},
            views=args.views, workers=args.workers, offset=args.offset)


if __name__ == "__main__":
    main()
