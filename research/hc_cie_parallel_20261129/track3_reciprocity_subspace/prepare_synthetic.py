#!/usr/bin/env python3
"""Track 3 frozen scalar-TM acquisition, offline fine forward and archive replay."""
from __future__ import annotations

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from collections import deque
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
import traceback

import numpy as np
from scipy import __version__ as scipy_version

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("INV_SLAM_ROOT", HERE.parents[2])).resolve()
SRAP = REPO / "research/srap_cie_array_study_20261121"
LA = REPO / "research/limited_aperture_routed_dr_20261120"
R8 = REPO / "research/delegated/max_struct_r1/r8_worktree"
sys.path[:0] = [str(SRAP), str(R8), str(REPO)]

import data2d
import legacy_la
from research.research_max_struct_r8.src.fresnel_adapter import operators
from research.research_max_struct_r8.src.paper_physics import EqualAreaGreen, austria


SIDE = 32
WIDTH = 2.0
K = 2 * np.pi * 400e6 / 3e8
COUNTS = (10, 18, 24, 36)
GEOMETRIES = ("half180", "arc120", "line_opposite", "offset_txrx")
ARCHIVE_GEOMETRIES = ("PW180_10x20", "PW120_10x20", "LS_LINE_OPPOSITE_10x20")
SRAP_SELECTION = ((1, 5), (2, 1), (3, 2), (4, 0), (7, 4), (15, 3))
NOISE_BASE = 20261129031
FRACTION = 0.10
FORWARD_RTOL = 2e-8


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, writer, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            writer(file)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def write_json(path, data):
    atomic_write(path, lambda stream: json.dump(data, stream, indent=2, ensure_ascii=False), "w")


def write_npz(path, **arrays):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays), "w+b")


def sha256(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def model_centers(side):
    return legacy_la.grid(side, WIDTH)


def source_layout():
    # Breadth-first bisection keeps every new source nested and the original
    # ten columns first. Ordering the original intervals by bit reversal
    # distributes the partial highest-density level spatially.
    first_round = sorted(range(9), key=lambda index: f"{index:04b}"[::-1])
    queue = deque((Fraction(i, 9), Fraction(i + 1, 9)) for i in first_round)
    fractions = []
    for _ in range(COUNTS[-1] - COUNTS[0]):
        low, high = queue.popleft()
        middle = (low + high) / 2
        fractions.append(float(middle))
        queue.extend(((low, middle), (middle, high)))
    fractions = np.array(fractions)[:, None]
    base = [data2d.configuration(name) for name in ARCHIVE_GEOMETRIES]
    arrays = []
    for array in base:
        appended = array.tx[0] + fractions * (array.tx[-1] - array.tx[0])
        arrays.append((array.tx_kind, np.vstack((array.tx, appended)), array.receiver_points))
    arrays.append((arrays[0][0], arrays[0][1],
                   data2d.RANGE * data2d.unit_from_degrees(np.linspace(54, 225, 20))))
    arrays.append(("plane_wave", (210 + 17 * np.arange(8))[:, None],
                   data2d.RANGE * data2d.unit_from_degrees(np.linspace(236, 341, 16))))
    return arrays


def build_operators(fine, arrays):
    start, cpu = time.perf_counter(), time.process_time()
    coarse_points, fine_points = model_centers(SIDE), model_centers(fine)
    fine_green = EqualAreaGreen(fine_points, (fine, fine), WIDTH / fine / np.sqrt(np.pi), K)

    source_indices, receiver_indices = {}, {}
    e_coarse, e_fine, gains = [], [], []
    offset = 0
    for kind in ("plane_wave", "line_source"):
        participating = [i for i, a in enumerate(arrays) if a[0] == kind]
        layouts = [arrays[i][1] for i in participating]
        sources, ids = np.unique(np.concatenate(layouts), axis=0, return_inverse=True)
        for i, indices in zip(participating, np.split(ids, np.cumsum([len(a) for a in layouts])[:-1]),
                              strict=True):
            source_indices[i] = indices + offset
        if kind == "plane_wave":
            directions = data2d.unit_from_degrees(sources[:, 0])
            e_coarse.append(np.exp(1j * K * (coarse_points @ directions.T)))
            e_fine.append(np.exp(1j * K * (fine_points @ directions.T)))
            gains.append(np.ones(len(sources)))
        else:
            reference_e = data2d.line_wave(model_centers(128), sources, K)
            gain = 1 / np.sqrt(np.mean(abs(reference_e) ** 2, axis=0))
            e_coarse.append(data2d.line_wave(coarse_points, sources, K) * gain)
            e_fine.append(data2d.line_wave(fine_points, sources, K) * gain)
            gains.append(gain)
        offset += len(sources)

    layouts = [a[2] for a in arrays]
    rx, ids = np.unique(np.concatenate(layouts), axis=0, return_inverse=True)
    receiver_indices.update(enumerate(np.split(ids, np.cumsum([len(a) for a in layouts])[:-1])))
    physical = dict(
        e_coarse=np.concatenate(e_coarse, axis=1), e_fine=np.concatenate(e_fine, axis=1),
        s_coarse=operators(coarse_points, None, rx, WIDTH / SIDE, K, dense=False)["S"],
        s_fine=operators(fine_points, None, rx, WIDTH / fine, K, dense=False)["S"],
        gain=np.concatenate(gains), source_indices=source_indices, receiver_indices=receiver_indices,
        green=fine_green, fine_points=fine_points,
    )
    timing = dict(fine_side=fine, unique_source_count=offset, unique_receiver_count=len(rx),
                  green_kernel_fft_setups=1, wall_s=time.perf_counter() - start,
                  cpu_s=time.process_time() - cpu)
    return physical, timing


def anchor(group, geometry):
    """Return original public data path and PCG64 seed, also shared across Austria contrast."""
    if group:
        if geometry >= len(ARCHIVE_GEOMETRIES):
            return None, None, None
        array = ARCHIVE_GEOMETRIES[geometry].lower()
        old_id = f"s2d_{group:03d}__{array}"
        return SRAP / "data/public" / f"{old_id}.npz", [data2d.NOISE_SEED, group, (1, 2, 5)[geometry], 0], old_id
    if geometry == 0:
        old_id = "la180_austria_rot0_eps3p5"
        return LA / ".runs/public" / f"{old_id}.npz", 202611201004, old_id
    if geometry == 1:
        old_id = "dev__la120_austria_eps3p5__pw120_10x20"
        return SRAP / "data/public" / f"{old_id}.npz", [data2d.NOISE_SEED, 10, 1, 1], old_id
    return None, None, None


def gaussian(seed, shape):
    rng = np.random.default_rng(np.random.SeedSequence(seed) if isinstance(seed, list) else seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def noise_plan(group, geometry):
    archive, seed, old_id = anchor(group, geometry)
    generated_seed = [NOISE_BASE, group, geometry, int(seed is not None)]
    if seed is None:
        white = gaussian(generated_seed, (20, 36))
    else:
        white = np.column_stack((gaussian(seed, (20, 10)), gaussian(generated_seed, (20, 26))))
    return white, archive, old_id, seed, generated_seed


def apply_noise(clean, white):
    noise = white * (FRACTION * np.linalg.norm(clean) / np.linalg.norm(white))
    return clean + noise, noise


def relative_difference(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def read_anchor(path, e, s):
    with np.load(path, allow_pickle=False) as old:
        archived_e, archived_s, archived_y = old["E"], old["S"], old["Y"]
    checks = dict(E=relative_difference(e[:, :10], archived_e), S=relative_difference(s, archived_s))
    if max(checks.values()) > 1e-12:
        raise RuntimeError(f"Archived operator mismatch {path}: {checks}")
    e[:, :10] = archived_e
    return archived_s, archived_y, checks


def prepare_material(output, arrays, physical, material_id, group, eps, family, fine):
    started, cpu_start = time.perf_counter(), time.process_time()
    fine_points = physical["fine_points"]
    if group:
        chi = data2d.random_material(fine_points, group, family)
    else:
        chi = austria(fine_points, eps)
    truth = data2d.area_average(chi, fine, SIDE)
    original = SRAP / "data/truth" / f"{material_id}__pw180_10x20.npz" if group else None
    if original is not None:
        with np.load(original, allow_pickle=False) as historic:
            if str(historic["family"]) != data2d.FAMILY_NAMES[family]:
                raise RuntimeError(f"Frozen SRAP object family mismatch {material_id}")
            truth_replay = relative_difference(truth, historic["m"])
        if truth_replay > 1e-12:
            raise RuntimeError(f"Frozen SRAP material mismatch {material_id}: {truth_replay}")
    else:
        truth_replay = None

    start_forward, cpu_forward = time.perf_counter(), time.process_time()
    clean, costs = legacy_la.fine_solve(chi, physical["e_fine"], physical["s_fine"],
                                       physical["green"].apply, physical["green"].diagonal,
                                       rtol=FORWARD_RTOL)
    costs.update(wall_s=time.perf_counter() - start_forward, cpu_s=time.process_time() - cpu_forward,
                 rtol=FORWARD_RTOL, fine_side=fine)
    eval_src, eval_rx = physical["source_indices"][4], physical["receiver_indices"][4]
    eval_clean = clean[np.ix_(eval_rx, eval_src)]
    eval_seed = [NOISE_BASE, group, 4, 2]
    eval_y, _ = apply_noise(eval_clean, gaussian(eval_seed, eval_clean.shape))
    heldout = dict(E=physical["e_coarse"][:, eval_src], S=physical["s_coarse"][eval_rx],
                   Y=eval_clean, Y_noisy=eval_y, mask=np.ones(eval_y.shape, dtype=bool),
                   truth=truth)
    write_npz(output / "truth" / f"{material_id}.npz", fine_truth=chi.reshape(fine, fine),
              truth=truth, fine_shape=np.array([fine, fine]), shape=np.array([SIDE, SIDE]))

    case_receipts = []
    for geo, name in enumerate(GEOMETRIES):
        tx_ids, rx_ids = physical["source_indices"][geo], physical["receiver_indices"][geo]
        e = physical["e_coarse"][:, tx_ids].copy()
        e_fine = physical["e_fine"][:, tx_ids]
        s = physical["s_coarse"][rx_ids]
        clean_all = clean[np.ix_(rx_ids, tx_ids)]
        white, archive, old_id, anchor_seed, generated_seed = noise_plan(group, geo)
        archive_checks = None
        archive_y = None
        if archive is not None:
            s, archive_y, archive_checks = read_anchor(archive, e, s)
        for count in COUNTS:
            observed_case = f"{material_id}__{name}__s{count:02d}"
            scale = float(np.sqrt(10 / count))
            train_e = e[:, :count] * scale
            train_clean = clean_all[:, :count] * scale
            y, noise = apply_noise(train_clean, white[:, :count])
            archived = archive_y is not None and count == 10 and (group or eps == 3.5)
            replay = None
            if archived:
                replay = relative_difference(archive_y, y)
                if replay > 2e-7:
                    raise RuntimeError(f"Frozen archive replay mismatch {old_id}: {replay}")
                y = archive_y
                noise = y - train_clean
            kind, tx, rx = arrays[geo]
            reference_gain = physical["gain"][tx_ids[:count]]
            meta = dict(
                case=observed_case, object_id="austria" if group == 0 else material_id,
                geometry=name, n_sources=count, n_receivers=len(rx), eps=eps,
                frequency_hz=400e6, free_space_wavespeed_m_s=3e8, width_m=WIDTH,
                fine_side=fine, coarse_side=SIDE, k_m_inverse=K,
                kdx_convention="k times uniform coarse voxel width",
                array_source_kind=kind, rx_m=rx.tolist(),
                tx_degrees=tx[:count, 0].tolist() if kind == "plane_wave" else None,
                tx_m=tx[:count].tolist() if kind == "line_source" else None,
                source_ids=list(range(count)), rx_ids=list(range(len(rx))),
                source_reference_gain=reference_gain.tolist(), source_common_scale=scale,
                reference_sum_mean_incident_power=10.0,
                coarse_sum_mean_incident_power=float(np.sum(abs(train_e) ** 2) / SIDE ** 2),
                fine_sum_mean_incident_power=float(np.sum(abs(e_fine[:, :count] * scale) ** 2) / fine ** 2),
                noise_relative=FRACTION,
                stored_delta=float(np.linalg.norm(noise)), mask="all channels",
                noise_rng="PCG64 real block first, imaginary block second; leading source columns shared",
                anchor_noise_seed=anchor_seed, additional_noise_seed=generated_seed,
                old_observation_id=old_id, training_observation_archived=bool(archived),
                exposure="previously exposed material shape or map",
            )
            write_npz(output / "train" / f"{observed_case}.npz", E=train_e, S=s, Y=y,
                      mask=np.ones(y.shape, dtype=bool), kdx=np.asarray(K * WIDTH / SIDE, dtype=complex),
                      shape=np.array([SIDE, SIDE]), meta=np.array(json.dumps(meta)))
            write_npz(output / "eval" / f"{observed_case}.npz", train_clean=train_clean,
                      **heldout)
            case_receipts.append(dict(
                case=observed_case, archive_source=str(archive.relative_to(REPO)) if archive else None,
                archive_sha256=sha256(archive) if archive else None,
                archive_operator_checks=archive_checks, archive_y_replay_relative=replay,
                measured_noise_relative=float(np.linalg.norm(noise) / np.linalg.norm(train_clean)),
                coarse_sum_mean_incident_power=meta["coarse_sum_mean_incident_power"],
                fine_sum_mean_incident_power=meta["fine_sum_mean_incident_power"],
            ))
    return dict(material_id=material_id, material_group=group, eps=eps, fine_side=fine,
                family=data2d.FAMILY_NAMES[family] if group else "Austria",
                material_exposure="existing previously scored shape (Austria) or material map (SRAP)",
                archived_truth_relative_error=truth_replay,
                archived_truth_sha256=sha256(original) if original else None,
                forward=costs, heldout_noise_seed=eval_seed, cases=case_receipts,
                wall_s=time.perf_counter() - started, cpu_s=time.process_time() - cpu_start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "data/synthetic")
    parser.add_argument("--material", action="append", help="Optional repeatable frozen material ID filter.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    material_specs = [
        ("austria_eps3p5", 0, 3.5, None, 150),
        ("austria_eps5p0", 0, 5.0, None, 150),
        ("austria_eps7p0", 0, 7.0, None, 150),
    ] + [(f"s2d_{index:03d}", index, None, family, 96) for index, family in SRAP_SELECTION]
    selected = [spec for spec in material_specs if not args.material or spec[0] in args.material]
    if args.material and {spec[0] for spec in selected} != set(args.material):
        parser.error("Unknown material ID")
    arrays = source_layout()
    verify = np.random.default_rng(data2d.FAMILY_SEED).permutation(np.repeat(np.arange(6), 4))
    assert all(index == np.where(verify == family)[0][0] + 1 for index, family in SRAP_SELECTION)

    t0, cpu0 = time.perf_counter(), time.process_time()
    started = utc()
    log_path = output / "attempts" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S.%fZ}-{os.getpid()}.json"
    physical = {}
    receipt = dict(started_utc=started, status="RUNNING", threads=1, workers=1,
                   platform=platform.platform(), python=platform.python_version(),
                   numpy=np.__version__, scipy=scipy_version,
                   selected=[spec[0] for spec in selected], setups=[], materials=[],
                   freeze_sha256=sha256(HERE / "SYNTHETIC_FREEZE.md"),
                   source_sha256=sha256(Path(__file__)),
                   holdout=dict(tx_degrees=arrays[4][1][:, 0].tolist(), rx_m=arrays[4][2].tolist(),
                                clean_Y_key="Y", noisy_Y_key="Y_noisy"),
                  )
    try:
        write_json(log_path, receipt)
        for spec in selected:
            fine = spec[-1]
            if fine not in physical:
                physical[fine], setup = build_operators(fine, arrays)
                receipt["setups"].append(setup)
            row = prepare_material(output, arrays, physical[fine], *spec)
            receipt["materials"].append(row)
            write_json(log_path, receipt)
            print(f"{utc()} {row['material_id']} {len(row['cases'])} cases, "
                  f"{row['forward']['forward_rhs']} RHS, {row['wall_s']:.2f} s", flush=True)
        receipt["status"] = "COMPLETE"
    except BaseException:
        receipt.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        receipt.update(ended_utc=utc(), wall_s=time.perf_counter() - t0, cpu_s=time.process_time() - cpu0)
        write_json(log_path, receipt)


if __name__ == "__main__":
    main()
