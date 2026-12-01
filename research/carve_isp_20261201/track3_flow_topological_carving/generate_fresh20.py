"""Generate the frozen Track 3 fine-grid confirmation data using Mac CPU only."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
from math import pi
import os
from pathlib import Path
import secrets
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import ConvexHull, distance

from inputs_track3 import FRESH_IDS, HERE, PART1, SMOKE_ID, coords, port_model, tap
from large_data import pixel_average

sys.path.insert(0, str(PART1))
from fine_fallback import support_lu_cpu

FORMAL = HERE / "inputs/fresh20"
SMOKE = HERE / "inputs/smoke"
DESIGN = HERE / "FRESH20_DESIGN_ZH.md"
FIELDS = tap.ONLINE_OBSERVATION_KEYS
FAMILIES = ("eccentric_double_ring", "open_notch", "separated_dual",
            "two_interior_cavities", "graded_cluster")
ELECTRICAL = (2.25, 2.80, 3.40, 4.05)
GRIDS = ((32, 96), (32, 96), (48, 144), (48, 144))
LEVELS = (.06, .08, .10)


def _ellipse(x, y, xc, yc, a, b):
    return ((x - xc) / a)**2 + ((y - yc) / b)**2


def _level(x, y, p, family):
    if family == 0:
        outer = _ellipse(x, y, 0., 0., .48, .32 + .055*p[0])
        cut = _ellipse(x, y, .038*(p[1] - .5), .045*(p[2] - .5), .334, .221 + .033*p[3])
        mid = _ellipse(x, y, -.043*p[4], .041*p[5], .235, .128 + .028*p[6])
        center = _ellipse(x, y, -.032*p[4], .04*p[5], .119, .063 + .015*p[7])
        return ((outer <= 1) & (cut >= 1)) + (.66 + .27*p[8]) * ((mid <= 1) & (center >= 1))
    if family == 1:
        host = (np.abs(x)/.48)**4 + (np.abs(y)/(.295 + .075*p[0]))**4 <= 1
        notch = _ellipse(x, y, .25 + .075*p[1], .06*(p[2] - .5), .32, .16 + .063*p[3]) <= 1
        bevel = (x < -.2) & (y < -(.27 + .11*x + .025*p[4]))
        return (host & ~notch & ~bevel).astype(float)
    if family == 2:
        left = _ellipse(x, y, -(.24 + .055*p[0]), .09*(p[1] - .5), .13 + .035*p[2], .21)
        right = _ellipse(x, y, .24 + .065*p[3], .075*(p[4] - .5), .129, .14 + .025*p[5])
        return np.maximum((left <= 1).astype(float), (.71 + .26*p[6]) * (right <= 1))
    if family == 3:
        host = (np.abs(x)/.48)**6 + (np.abs(y)/(.28 + .08*p[0]))**4 <= 1
        left = _ellipse(x, y, -.21 + .045*p[1], .11*(p[2] - .5), .098, .124 + .02*p[3]) <= 1
        right = _ellipse(x, y, .17 + .048*p[4], .09*(p[5] - .5), .111, .10 + .055*p[6]) <= 1
        taper = np.clip(.87 + .22*x + .17*y, .6, 1.)
        return taper * (host & ~left & ~right)
    left = _ellipse(x, y, -.23 + .025*p[0], .09, .26, .21)
    right = _ellipse(x, y, .20 + .048*p[1], -.10, .23, .22)
    upper = _ellipse(x, y, .08, .20 + .036*p[2], .19, .145)
    return np.maximum.reduce(((left < 1) * (.70 + .30*(1 - np.minimum(left, 1))),
                              (right < 1) * (.56 + .26*(1 - np.minimum(right, 1))),
                              (upper < 1) * (.42 + .20*p[3])))


def _diameter(points):
    hull = points[ConvexHull(points).vertices]
    return float(distance.pdist(hull).max())


def _material(fine_side, family, rng, peak):
    params = rng.random(12)
    angle = rng.uniform(-pi, pi)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.asarray([[c, -s], [s, c]])
    anchor = coords(384) * 1.28
    boundary = anchor[_level(*anchor.T, params, family) > 0] @ rotation.T
    target_diameter = rng.uniform(.92, .96)
    scale = target_diameter / _diameter(boundary)
    lo, hi = boundary.min(axis=0), boundary.max(axis=0)
    half_clear = np.maximum(.48 - scale*(hi-lo)/2, 0.)
    shift = rng.uniform(-1., 1., 2) * half_clear
    origin = (lo + hi) / 2.
    centers = coords(fine_side)
    levels = np.zeros(len(centers))
    for offset in coords(3) / fine_side:
        local = ((centers + offset - shift) / scale + origin) @ rotation
        levels += _level(*local.T, params, family) / 9.
    occupied = levels > 0
    by_edge = occupied.reshape(fine_side, fine_side)
    if np.any(by_edge[[0, -1], :]) or np.any(by_edge[:, [0, -1]]):
        raise RuntimeError("Fine support reaches the domain edge")
    m = levels * (peak / np.max(levels))
    recipe = {
        "family": FAMILIES[family], "parameters": params.tolist(), "rotation_radians": angle,
        "translation": shift.tolist(), "diameter_target": target_diameter, "scale": scale,
        "actual_peak": float(m.max()), "diameter": _diameter(centers[occupied]),
        "support_cells": int(occupied.sum()),
    }
    return m, recipe


def _layout(rng):
    phase = rng.uniform(0., 2*pi)
    tx = phase + np.arange(20) * (2*pi/20)
    rx = phase + .047 + np.arange(40) * (2*pi/40)
    held_tx = phase + .123 + np.arange(8) * (2*pi/8)
    held_rx = phase + .092 + np.arange(16) * (2*pi/16)
    return tx, rx, held_tx, held_rx


def _noise(y, rms, rng):
    direction = rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)
    noise = rms * np.sqrt(y.size) * direction / np.linalg.norm(direction)
    return y + noise


def _sealed_receipt(path, identity):
    previous = json.loads(path.read_text())
    if any(previous.get(key) != value for key, value in identity.items()):
        raise RuntimeError("Existing private generation receipt identifies a different freeze")
    return previous


def _generation_identity(root, freeze):
    receipt = root / "offline/generation_identity.json"
    identity = {
        "freeze_sha256": hashlib.sha256(freeze.read_bytes()).hexdigest(),
        "design_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if receipt.exists():
        return _sealed_receipt(receipt, identity)
    result = dict(identity, entropy=secrets.randbits(128))
    tap._save_json(receipt, result)
    return result


def _case(task):
    root, key, slot, seed, smoke = task
    output, offline = root/"online", root/"offline"
    receipt = offline/"completion"/f"{key}.json"
    if receipt.exists():
        record = json.loads(receipt.read_text())
        paths = (output/"operators"/f"{key}.npz", output/"observations"/f"{key}.npz",
                 offline/f"{key}.npz")
        if not all(path.is_file() for path in paths):
            raise RuntimeError(f"{key}: completed receipt without all arrays")
        return record
    start, cpu_start = perf_counter(), process_time()
    group, family = divmod(slot, len(FAMILIES))
    electrical, (side, fine) = ELECTRICAL[group], GRIDS[group]
    if smoke:
        electrical, side, fine = 2.25, 16, 48
    geometry_rng, port_rng, noise_rng = (np.random.default_rng(
        np.random.SeedSequence([seed, slot, stream])) for stream in (1, 2, 3))
    peak = 3.22 + (6.37 - 3.22) * ((3*family + 2*group) % 5)/4 + geometry_rng.uniform(-.02, .02)
    level = LEVELS[(family + 2*group) % len(LEVELS)]
    phase_tx, phase_rx, held_tx, held_rx = _layout(port_rng)
    try:
        fine_m, recipe = _material(fine, family, geometry_rng, peak)
        diameter_electrical = electrical * recipe["diameter"]
        if not 2. <= diameter_electrical <= 4.:
            raise RuntimeError(f"Fine support diameter {diameter_electrical}λ outside 2–4λ")
        coarse_m = pixel_average(fine_m, fine, side)
        fine_B, fine_S = port_model(fine, electrical, np.r_[phase_tx, held_tx], np.r_[phase_rx, held_rx])
        fine_k, fine_r = 2*pi*electrical, 1/(fine*np.sqrt(pi))
        current, solve = support_lu_cpu(fine_m, (fine_B, fine_S, None, coords(fine), fine_r, fine_k))
        counts = Counter()
        fine_green = tap.FFTGreen(tap._kernel(coords(fine), (fine, fine), fine_r, fine_k),
                                  (fine, fine), counts)
        rhs = fine_m[:, None] * fine_B
        residual = np.linalg.norm(current-fine_m[:, None]*fine_green.apply(current)-rhs, axis=0)
        relative = residual / np.linalg.norm(rhs, axis=0)
        if not np.isfinite(relative).all() or np.any(relative > 1e-8):
            raise RuntimeError("Fine current failed the original all-source residual audit")
        born = fine_S @ rhs
        field = fine_S @ current
        clean = field[:len(phase_rx), :len(phase_tx)]
        clean_held = field[len(phase_rx):, len(phase_tx):]
        rms = level * np.linalg.norm(clean) / np.sqrt(clean.size)
        y = _noise(clean, rms, noise_rng)
        y_held = _noise(clean_held, rms, noise_rng)
        centers, radius = coords(side), 1/(side*np.sqrt(pi))
        shape = (side, side)
        B, S = port_model(side, electrical, phase_tx, phase_rx)
        held_B, held_S = port_model(side, electrical, held_tx, held_rx)
        tx_ids, rx_ids = np.arange(len(phase_tx)), np.arange(len(phase_rx))
        held_tx_ids = len(tx_ids) + np.arange(len(held_tx))
        held_rx_ids = len(rx_ids) + np.arange(len(held_rx))
        common = dict(B=B, Y=y, mask=np.ones(y.shape, dtype=bool), source_ids=tx_ids,
                      receiver_ids=rx_ids, m_init=np.zeros(len(centers)))
        if set(common) != set(FIELDS):
            raise RuntimeError("Online fields do not match Track 3 fixture format")
        operator = dict(S=S, centers=centers, kernel0=tap._kernel(centers, shape, radius, fine_k),
                        shape=np.asarray(shape), k0=np.asarray(fine_k), radius=np.asarray(radius))
        tap._save_npz(offline/f"{key}.npz", material_fine=fine_m.reshape(fine, fine),
                      material_coarse=coarse_m.reshape(shape), training_clean=clean,
                      held_clean=clean_held, held_y=y_held, held_s=held_S, held_b=held_B,
                      held_source_ids=held_tx_ids, held_receiver_ids=held_rx_ids,
                      train_tx_angles=phase_tx, train_rx_angles=phase_rx, held_tx_angles=held_tx,
                      held_rx_angles=held_rx, fine_original_relative_residual=relative)
        tap._save_npz(output/"operators"/f"{key}.npz", **operator)
        tap._save_npz(output/"observations"/f"{key}.npz", **common)
        meta = {"case_id": key, "operator_id": key, "suite": "fresh_smoke" if smoke else "fresh20",
                "cohort": "smoke" if smoke else "new_confirmation", "shape": list(shape),
                "lower": 0., "upper": 20., "delta": float(level*np.linalg.norm(clean)),
                "measured": False, "tx": len(tx_ids), "rx": len(rx_ids), "channels": clean.size,
                "metadata": {"noise_relative": level, "source_wave": "plane_wave", "electrical": electrical,
                             "receiver_radius_roi": 1.8, "aperture": "full"}}
        born_train = born[:len(phase_rx), :len(phase_tx)]
        mask48 = pixel_average((fine_m > 0).astype(float), fine, 48) >= .5
        signature = hashlib.sha256(np.packbits(mask48).tobytes()).hexdigest()
        record = dict(key=key, status="qualified", slot=slot, terminal=electrical, recipe=recipe,
                      fine_grid=fine, diameter_in_wavelengths=diameter_electrical,
                      fine_state_max=float(relative.max()), max_state_tolerance=1e-8,
                      material_support_sha256_48=signature,
                      relative_born_disagreement=float(np.linalg.norm(clean-born_train)/np.linalg.norm(clean)),
                      original_solve=solve, independent_state_audit_counts=dict(counts),
                      wall_s=perf_counter()-start, cpu_s=process_time()-cpu_start, online=meta)
        tap._save_json(receipt, record)
        return record
    except (ValueError, RuntimeError, MemoryError, OSError) as error:
        failed = dict(key=key, status="failed", slot=slot, reason=repr(error),
                      wall_s=perf_counter()-start, cpu_s=process_time()-cpu_start)
        path = offline / "failures" / f"{key}-{secrets.token_hex(4)}.json"
        tap._save_json(path, failed)
        return failed


def _run(root, smoke, freeze, workers):
    for relative in ("online/operators", "online/observations", "offline/completion", "offline/failures"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    if smoke:
        keys, order, entropy = (SMOKE_ID,), (2,), 202612010301
    else:
        keys = FRESH_IDS
        private = _generation_identity(root, freeze)
        entropy = private["entropy"]
        order = np.random.default_rng(np.random.SeedSequence([entropy, 902])).permutation(len(keys))
    tasks = [(root, key, int(slot), entropy, smoke) for key, slot in zip(keys, order, strict=True)]
    if workers == 1:
        rows = list(map(_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_case, tasks))
    qualified = [row for row in rows if row["status"] == "qualified"]
    recorded = [row["key"] for row in qualified]
    seen = [row["material_support_sha256_48"] for row in qualified]
    if len(set(seen)) != len(seen):
        raise RuntimeError("Identical coarse support signatures in the confirmation observations")
    tap._save_json(root/"online/manifest.json", {
        "schema": tap.SCHEMA, "ids": recorded, "observations": {row["key"]: row["online"] for row in qualified}
    })
    tap._save_json(root/"offline/ACQUISITION_AUDIT.json", {
        "smoke": smoke, "planned": list(keys), "qualified": recorded,
        "wall_seconds_summed": sum(row["wall_s"] for row in rows),
        "cpu_seconds_summed": sum(row["cpu_s"] for row in rows),
        "max_forward_state_relative_residual": max((row["fine_state_max"] for row in qualified), default=None),
        "completed": rows,
    })
    print(json.dumps({"qualified": len(recorded), "planned": len(keys), "root": str(root),
                      "failed": [row for row in rows if row["status"] == "failed"]}, indent=2))
    return 0 if len(recorded) == len(keys) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--freeze", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if not args.smoke and (not args.freeze.is_file() or not args.freeze.stat().st_size):
        parser.error("Provide the existing final algorithm and scoring freeze file")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    root = SMOKE if args.smoke else FORMAL
    private = root / "offline"
    private.mkdir(parents=True, exist_ok=True)
    with (private / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"An acquisition process already owns {root}")
        raise SystemExit(_run(root, args.smoke, args.freeze, args.workers))
