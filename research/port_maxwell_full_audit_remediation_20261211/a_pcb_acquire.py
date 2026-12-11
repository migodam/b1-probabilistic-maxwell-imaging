"""Acquire paired 4 GHz PCB measurements and seal independent fine-grid truths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import sys

import a_pcb_fft as fft

sys.path.insert(0, str(fft.HERE.parent / "port_maxwell_regime3_dispersive_closure_20261209"))
import imaging_model as old
from imaging_fit import get_arrays
from calibration import embedded
from circuit_twin import C0, CORNERS, external_loads, feed, make_board
from design import ACTIVE, HARDWARE_FREQUENCY_HZ, loads, material, wave_noise
from network import load, upper, z_to_s
from touchstone_io import s_to_y, sym, y_to_s
import numpy as np

HERE = fft.HERE
WORK = HERE.parents[1] / ".artifacts" / HERE.name / "a_pcb"
EVIDENCE = HERE / "evidence"
CAPS = (0, 2, 5, 10, 20, 40, 60, 100)
MOTION = (0., .10, .25)
NOISE = (1e-4, 3e-4)
SEED = 202612110401
P, K = 4, 30
FIT_N, REF_N = 10, 20
F_HZ = 4e9
H2_HZ = 4.48e9
ACT = np.asarray(ACTIVE["3d"][4])
HOLD_STATES = (4, 3, 4)
FIT = dict(initial=.12, bound=4., amplitude=.75, smooth=.55, max_calls=8, linearized_max_calls=90,
           ftol=1e-9, gtol=1e-5)


def station_noise(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.)


def coil(n, f, motion, holdout):
    return fft.Fixture(n, f / F_HZ, motion, holdout=holdout)


def build_snapshot(job):
    frequency, motion = job
    path = WORK / f"snapshot_{frequency:g}_{motion:g}.npz"
    if path.exists():
        return
    started = perf_counter()
    fine = coil(REF_N, frequency, motion, holdout=frequency == F_HZ)
    z = [fine.empty]
    diagnostics = []
    materials = [material(fine, i) for i in range(-1, 6)]
    for x in materials:
        z.append(fine.impedance(x))
        diagnostics.append((fine.last_iteration, fine.last_residual))
    old.save_npz(path, z=np.stack(z), truth=np.stack(materials[1:]), development=materials[0],
                 diagnostics=np.asarray(diagnostics), elapsed=perf_counter() - started)
    print(f"snapshot {frequency:g} Hz {motion:g} mm {perf_counter()-started:.1f}s", flush=True)


def hardware(cap):
    return np.stack([make_board(np.array([F_HZ]), P, state, CORNERS["nominal"],
                                bypass_ff=cap, seed=17 * j)[0]
                     for j, state in enumerate(old.STATES)])


def front_end(motion):
    nominal = feed(np.array([F_HZ]), P, setup=1)[0]
    length = motion * 1e-3 * np.array([.35, -.20, .55, -.40])
    phase = np.exp(-2j * np.pi * F_HZ * np.sqrt(2.05) / C0 * length)
    # Input reference planes lie before the mechanically moved coax segment.
    phase = np.r_[phase, np.ones(P)]
    return phase[:, None] * nominal * phase[None, :]


def uc(z, gamma):
    qs = load(z_to_s(z[..., :12, :12])[0], ACT, gamma)[0]
    return sym(s_to_y(qs.conj()))


def bank(board, u):
    return old.relative_bank(old.all_states(board, u))


def make(workers, legal_only=False):
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    with np.load(fft.PEC / "evidence" / "legal_3d.npz", allow_pickle=False) as parent:
        ids, codes = parent["objects"], parent["p4_code"][:K]
    assert len(ids) == 6
    # Deterministic disjoint codes. They never enter the training input.
    rng_hold = np.random.default_rng(SEED + 1)
    seen = {tuple(row) for row in codes}
    hold_codes = []
    while len(hold_codes) < 8:
        row = tuple(rng_hold.integers(0, 3, size=8))
        if row not in seen:
            seen.add(row)
            hold_codes.append(row)
    gamma = loads(codes, frequency=F_HZ / HARDWARE_FREQUENCY_HZ)
    gh = loads(hold_codes, frequency=H2_HZ / HARDWARE_FREQUENCY_HZ)
    frequencies = (F_HZ,) if legal_only else (F_HZ, H2_HZ)
    for_frequency = [(freq, motion) for freq in frequencies for motion in MOTION]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(build_snapshot, for_frequency))
    snapshots = {job: get_arrays(WORK / f"snapshot_{job[0]:g}_{job[1]:g}.npz") for job in for_frequency}
    nominal = snapshots[F_HZ, 0.]
    # The legal background comes from an independent cold, target-free reference.
    ub = uc(nominal["z"][0], gamma)
    external = np.stack([value[0] for value in external_loads(np.array([F_HZ]), P).values()])
    rng = np.random.default_rng(SEED)
    blank_noise = np.stack([wave_noise(rng, len(old.STATES), P).reshape(len(old.STATES), P, P)
                            for _ in range(len(ids) * K)]).reshape(len(ids), K, len(old.STATES), P, P) / np.sqrt(2.)
    target_noise = np.stack([wave_noise(rng, K, P) for _ in ids]) / np.sqrt(2.)
    ext_noise = np.stack([wave_noise(rng, K * len(HOLD_STATES), P).reshape(K, len(HOLD_STATES), P, P)
                          for _ in ids]) / np.sqrt(2.)
    h1_noise = station_noise(rng, (len(ids), 2, P))
    h2_noise = np.stack([wave_noise(rng, len(hold_codes), P) for _ in ids]) / np.sqrt(2.)
    old.save_npz(WORK / "legal_geometry.npz", objects=ids, z0=nominal["z"][0, :12, :12],
                 z0_h1=nominal["z"][0], codes=codes,
                 active=ACT, gamma=gamma, u_blank=ub, external=external)
    boards, coupon, workpoint, blank = [], [], [], []
    empty, targets, exterior, h1, h2, empty_h1, empty_h2, drift, uq = ([] for _ in range(9))
    h1_ind = np.ix_([12, 13], ACT)
    for mm in MOTION:
        z = snapshots[F_HZ, mm]["z"]
        us = np.stack([uc(zr, gamma) for zr in np.concatenate((z[:1], z[2:]), axis=0)])
        se = z_to_s(z)[0]
        h1.append(se[2:][:, h1_ind[0], h1_ind[1]])
        empty_h1.append(se[0][h1_ind])
        if not legal_only:
            sa = z_to_s(snapshots[H2_HZ, mm]["z"])[0]
            h2.append(np.stack([load(wave, ACT, gh)[0] for wave in sa[2:]]))
            empty_h2.append(load(sa[0], ACT, gh)[0])
        uq.append(us)
    uq = np.stack(uq)
    motion_feeds = [front_end(mm) for mm in MOTION]
    for cap in CAPS:
        board = hardware(cap)
        boards.append(board[0])
        coupon.append(bank(board, np.eye(P)))
        workpoint.append(bank(board, ub))
        cold_raw = np.stack([old.pcb_wave(motion_feeds[0], state, ub) for state in board], axis=1)
        blank.append(cold_raw)
        cap_targets, cap_exterior, cap_empty, cap_drift = [], [], [], []
        for feeder, us in zip(motion_feeds, uq, strict=True):
            rr = old.pcb_wave(feeder, board[0], us)
            cap_empty.append(rr[0])
            cap_targets.append(rr[1:])
            cap_exterior.append(np.stack([old.pcb_wave(feeder, board[j], us[1:] + load_j)
                                          for j, load_j in zip(HOLD_STATES, external, strict=True)], axis=2))
            new_d = bank(board, us[0])
            true_d = [bank(board, u) for u in us[1:]]
            cap_drift.append(np.stack([new_d, *true_d]))
        targets.append(cap_targets)
        exterior.append(cap_exterior)
        empty.append(cap_empty)
        drift.append(cap_drift)
    old.save_npz(WORK / "legal_wave.npz", board=boards, coupon=coupon, workpoint=workpoint,
                 blank=np.stack(blank)[None, :, None] + np.asarray(NOISE)[:, None, None, None, None, None, None] * blank_noise[None, None],
                 target=np.stack(targets)[None] + np.asarray(NOISE)[:, None, None, None, None, None, None] * target_noise[None, None, None])
    if legal_only:
        print(f"acquired lawful PCB input in {perf_counter()-t0:.1f}s", flush=True)
        return
    old.save_npz(WORK / "sealed.npz", target=targets, exterior=exterior, blank=blank, empty=empty,
                 h1=h1, h2=h2, empty_h1=empty_h1, empty_h2=empty_h2, h2_gamma=gh, hold_codes=hold_codes,
                 truth=nominal["truth"], exterior_eta=ext_noise, h1_eta=h1_noise, h2_eta=h2_noise,
                 receiver_eta=target_noise, standard_by_termination=drift, uq=uq)
    audit = {f"{freq:g}_{mm:g}": {"iterations_max": int(np.max(item["diagnostics"][:, 0])),
                                 "residual_max": float(np.max(item["diagnostics"][:, 1])),
                                 "wall_seconds": float(item["elapsed"])}
             for (freq, mm), item in snapshots.items()}
    old.write_json(EVIDENCE / "a_acquisition.json", dict(
        caps_ff=CAPS, motion_mm=MOTION, complex_rms=NOISE, seed=SEED, inverse=FIT_N, truth=REF_N,
        frequency_hz=F_HZ, holdout_hz=H2_HZ, patterns=K, active=ACT.tolist(), objects=ids.tolist(),
        box_mm=.24 * C0 / F_HZ * 1e3, source_visits_per_specimen_condition=(len(old.STATES)+1)*K*P,
        fit=FIT, fft_dense_6=fft.check(), fine_checks=audit, seconds=perf_counter() - t0))
    print(f"acquired full PCB array in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--legal-only", action="store_true")
    args = cli.parse_args()
    make(args.workers, args.legal_only)
